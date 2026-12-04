"""Build signer-disjoint browser extraction manifests and causal training windows."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'services/ml'))
from app.segmenter import SignSegmenter

FOCUS = json.loads((ROOT / 'ml/feature_spec.json').read_text())['segmentation']['short_window_labels']
CONTRASTS = ['water', 'eat', 'bread', 'hamburger', 'drink', 'many', 'spicy', 'salt', 'more', 'help', 'yes', 'no', 'finish']
LABELS = ['other', *FOCUS, *CONTRASTS]
CALIBRATION_SIGNERS = {'P7', 'P14', 'P30', 'P36', 'P10', 'P11', 'P20', 'P21'}


def make_manifest(source: Path, output: Path):
    held = set(json.loads((ROOT / 'docs/evaluation/model-baseline.json').read_text())['validation_signers'])
    ordering = set(json.loads((ROOT / 'ml/asl/artifacts/labels.json').read_text())) | set(FOCUS)
    rows = []
    for path in sorted((source / 'splits').glob('*.csv')):
        with path.open(encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                label = re.sub(r'_?\d+$', '', row['Gloss'].lower()).strip()
                if row['Participant ID'] not in held:
                    rows.append({'label': label, 'signer': row['Participant ID'], 'file': row['Video file'], 'split': path.stem, 'unknown': label not in ordering})
    rng = np.random.default_rng(515)
    selected = [row for row in rows if row['label'] in FOCUS]
    for label in CONTRASTS:
        pool = [row for row in rows if row['label'] == label]
        rng.shuffle(pool)
        chosen = {}
        for row in pool:
            chosen.setdefault(row['signer'], row)
        selected.extend(list(chosen.values())[:10])
    for label in sorted(ordering - set(LABELS)):
        pool = [row for row in rows if row['label'] == label]
        if pool:
            selected.append(pool[int(rng.integers(len(pool)))])
    unknown = sorted({row['label'] for row in rows} - ordering)
    rng.shuffle(unknown)
    for label in unknown[:64]:
        pool = [row for row in rows if row['label'] == label]
        selected.append(pool[int(rng.integers(len(pool)))])
    assert not {row['signer'] for row in selected} & held, 'Evaluation signer leaked into training manifest'
    assert len({row['file'] for row in selected}) == len(selected), 'Duplicate training source'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(selected, indent=2) + '\n')
    print(json.dumps({'clips': len(selected), 'signers': sorted({row['signer'] for row in selected}),
                      'focus_counts': dict(Counter(row['label'] for row in selected if row['label'] in FOCUS)),
                      'contrast_counts': dict(Counter(row['label'] for row in selected if row['label'] in CONTRASTS))}), flush=True)


def make_evaluation_manifest(source: Path, output: Path):
    """Extend the fixed regression cohort with every held-out focus video and controls."""
    held = set(json.loads((ROOT / 'docs/evaluation/model-baseline.json').read_text())['validation_signers'])
    selected = {row['file']: row for row in json.loads((ROOT / 'docs/evaluation/focus-broad-manifest.json').read_text())}
    rows = []
    for path in sorted((source / 'splits').glob('*.csv')):
        with path.open(encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                label = re.sub(r'_?\d+$', '', row['Gloss'].lower()).strip()
                if row['Participant ID'] in held:
                    rows.append({'label': label, 'signer': row['Participant ID'], 'file': row['Video file'], 'split': path.stem, 'unknown': False})
    for row in rows:
        if row['label'] in FOCUS:
            selected[row['file']] = row
    rng = np.random.default_rng(417)
    for label in CONTRASTS:
        signers = {row['signer'] for row in selected.values() if row['label'] == label}
        pool = [row for row in rows if row['label'] == label]
        rng.shuffle(pool)
        for row in pool:
            if len(signers) >= 2:
                break
            if row['signer'] not in signers:
                selected[row['file']] = row
                signers.add(row['signer'])
        assert len(signers) >= 2, f'Not enough independent contrast signers for {label}'
    assert {row['signer'] for row in selected.values()}.issubset(held)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(list(selected.values()), indent=2) + '\n')
    print(json.dumps({'clips': len(selected), 'per_class': dict(Counter(row['label'] for row in selected.values()))}), flush=True)


def clip_windows(clip: dict, stride: int = 2):
    """Use the serving buffer, normalization, dropout handling, and motion gate."""
    frames = [frame for frame in clip['landmarks'] if 'lm' in frame]
    active = [frame['timestampMs'] for frame in frames if any(frame['lm'][:126])]
    if not active:
        return []
    # Exclude the very edges of isolated clips, where a hand is entering/leaving.
    lower, upper = np.quantile(active, [.1, .95])
    segmenter = SignSegmenter()
    segmenter.stride = stride
    samples = []
    for frame in frames:
        candidate = segmenter.push(frame['lm'], frame['timestampMs'])
        if candidate is not None and lower <= frame['timestampMs'] <= upper:
            samples.append(candidate['window'])
    # Each recording has equal opportunity, rather than long videos dominating.
    if len(samples) > 8:
        samples = [samples[index] for index in np.linspace(0, len(samples) - 1, 8).astype(int)]
    return samples


def extracted_clips(directory: Path, manifest: Path, *, fingerprints=None):
    """Require every planned recording; failed decoding cannot silently shrink a split."""
    expected = json.loads(manifest.read_text())
    assert expected and len({row['file'] for row in expected}) == len(expected), 'Empty or duplicate manifest'
    clips = []
    for row in expected:
        path = directory / Path(row['file']).with_suffix('.json').name
        assert path.is_file(), f'Missing extracted recording: {row["file"]}'
        raw = path.read_bytes()
        clip = json.loads(raw)
        if fingerprints is not None: fingerprints[row['file']] = hashlib.sha256(raw).hexdigest()
        assert all(clip[key] == row[key] for key in ('file', 'label', 'signer')), f'Extraction metadata mismatch: {row["file"]}'
        assert clip.get('landmarks'), f'Empty extracted recording: {row["file"]}'
        clips.append({**clip, **row})
    return clips


def prepare(train_dir: Path, evaluation_dir: Path, output: Path, train_manifest: Path, evaluation_manifest: Path,
            *, labels=None, held_signers=None):
    labels = LABELS if labels is None else labels
    assert labels[0] == 'other' and len(set(labels)) == len(labels), 'Invalid training vocabulary'
    held = set(json.loads((ROOT / 'docs/evaluation/model-baseline.json').read_text())['validation_signers']) if held_signers is None else set(held_signers)
    arrays, targets, signers, files = [], [], [], []
    summary = {}
    for partition, directory, manifest in [('train', train_dir, train_manifest), ('evaluation', evaluation_dir, evaluation_manifest)]:
        clips = extracted_clips(directory, manifest)
        rejected = 0
        counts = Counter()
        skipped = []
        for clip in clips:
            assert (clip['signer'] in held) == (partition == 'evaluation'), 'Signer split contamination'
            samples = clip_windows(clip)
            rejected += not bool(samples)
            if not samples:
                skipped.append(clip['file'])
            target = labels.index(clip['label']) if clip['label'] in labels and not clip.get('unknown') else 0
            counts[labels[target]] += len(samples)
            for sample in samples:
                arrays.append(sample); targets.append(target); signers.append(clip['signer']); files.append(clip['file'])
        summary[partition] = {'clips': len(clips), 'clips_without_usable_windows': rejected,
            'skipped_recordings': skipped, 'windows_by_class': dict(counts),
            'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, X=np.stack(arrays).astype(np.float32), y=np.array(targets), signers=np.array(signers), files=np.array(files), labels=np.array(labels))
    summary.update({'windows': len(arrays), 'labels': labels, 'counts': dict(Counter(labels[index] for index in targets))})
    output.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    manifest = sub.add_parser('manifest'); manifest.add_argument('--source', type=Path, required=True); manifest.add_argument('--output', type=Path, required=True)
    evaluation = sub.add_parser('evaluation-manifest'); evaluation.add_argument('--source', type=Path, required=True); evaluation.add_argument('--output', type=Path, required=True)
    dataset = sub.add_parser('prepare'); dataset.add_argument('--train-traces', type=Path, required=True); dataset.add_argument('--evaluation-traces', type=Path, required=True); dataset.add_argument('--output', type=Path, required=True)
    dataset.add_argument('--train-manifest', type=Path, required=True); dataset.add_argument('--evaluation-manifest', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'manifest': make_manifest(args.source, args.output)
    elif args.command == 'evaluation-manifest': make_evaluation_manifest(args.source, args.output)
    else: prepare(args.train_traces, args.evaluation_traces, args.output, args.train_manifest, args.evaluation_manifest)
