"""Choose additional real-video negatives using training signers only.

Legacy native landmarks rank confusing classes; they never become training
features here. Selected source videos must be re-extracted by the browser.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort

from stream_dataset import FOCUS, ROOT


def base_label(label):
    return re.sub(r'_?\d+$', '', label.lower()).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--classes', type=int, default=24)
    parser.add_argument('--per-class', type=int, default=6)
    args = parser.parse_args()
    held = set(json.loads((ROOT / 'docs/evaluation/model-baseline.json').read_text())['validation_signers'])
    ordering = set(json.loads((ROOT / 'ml/asl/artifacts/labels.json').read_text()))
    prepared = ROOT / 'data/prepared'
    native_labels = [base_label(label) for label in json.loads((prepared / 'citizen_full_labels.json').read_text())]
    y = np.load(prepared / 'citizen_full_y.npy')
    signers = np.load(prepared / 'citizen_full_signers.npy')
    names = np.array(native_labels)[y]
    selected = np.flatnonzero(~np.isin(signers, sorted(held)) & ~np.isin(names, sorted(ordering)))
    assert not set(signers[selected]) & held, 'Evaluation signer used for mining'
    x = np.load(prepared / 'citizen_full_X.npy', mmap_mode='r')
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    model_path = args.model_dir / 'focus_classifier.onnx'
    session = ort.InferenceSession(str(model_path), sess_options=options)
    labels = json.loads((args.model_dir / 'focus_labels.json').read_text())
    focus = [labels.index(label) for label in FOCUS]
    scores = defaultdict(list)
    for start in range(0, len(selected), 256):
        indices = selected[start:start + 256]
        batch = np.array(x[indices], copy=True)
        probabilities = []
        for view in (batch, np.repeat(batch[:, 8:24], 2, axis=1), np.repeat(batch[:, 16:], 2, axis=1)):
            logits = session.run(None, {session.get_inputs()[0].name: view})[0]
            exp = np.exp(logits - logits.max(1, keepdims=True))
            probabilities.append((exp / exp.sum(1, keepdims=True))[:, focus].max(1))
        worst = np.max(probabilities, axis=0)
        for index, probability in zip(indices, worst):
            scores[str(names[index])].append(float(probability))
        if start % 10240 == 0:
            print(json.dumps({'mined_training_clips': start + len(indices), 'total': len(selected)}), flush=True)
    ranked = sorted(({'label': label, 'clips': len(values), 'confident_false_rate': float(np.mean(np.array(values) >= .7)),
                     'mean_focus_probability': float(np.mean(values))} for label, values in scores.items() if len(values) >= 6),
                    key=lambda row: (row['confident_false_rate'], row['mean_focus_probability']), reverse=True)
    # Common greetings/colors are useful kiosk rejection controls in addition to mined classes.
    chosen = list(dict.fromkeys([row['label'] for row in ranked[:args.classes]] + ['hello', 'red', 'blue', 'visit']))
    clips = json.loads(args.manifest.read_text())
    files = {row['file'] for row in clips}
    existing = defaultdict(set)
    for row in clips:
        existing[row['label']].add(row['signer'])
    pool = []
    for path in sorted((args.source / 'splits').glob('*.csv')):
        with path.open(encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                label = base_label(row['Gloss'])
                if row['Participant ID'] not in held and label in chosen:
                    pool.append({'label': label, 'signer': row['Participant ID'], 'file': row['Video file'], 'split': path.stem, 'unknown': label not in ordering})
    np.random.default_rng(517).shuffle(pool)
    added = []
    for row in pool:
        if row['file'] not in files and row['signer'] not in existing[row['label']] and len(existing[row['label']]) < args.per_class:
            clips.append(row); added.append(row); files.add(row['file']); existing[row['label']].add(row['signer'])
    assert not {row['signer'] for row in clips} & held, 'Evaluation signer added to training'
    assert len(clips) == len(files), 'Duplicate training recording'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(clips, indent=2) + '\n')
    report = {'method': __doc__, 'mining_model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'excluded_evaluation_signers': sorted(held), 'native_training_clips_ranked': len(selected),
        'added_clips': len(added), 'new_training_clips': len(clips), 'chosen_labels': chosen,
        'added_by_class': dict(Counter(row['label'] for row in added)), 'ranking': ranked[:60]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'ranking'}), flush=True)


if __name__ == '__main__': main()
