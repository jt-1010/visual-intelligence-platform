"""Select per-label recovery cuts from calibration profiles, then verify joint replay."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import shutil

from calibrate_stream_checkpoints import candidate_rank
import evaluate_focus
from stream_dataset import CALIBRATION_SIGNERS, FOCUS, ROOT


def label_counts(clips, label):
    return {'false_clips': sum(label in clip['events'] for clip in clips if clip['label'] != label),
        'single_target_clips': sum(clip['events'].count(label) == 1 for clip in clips if clip['label'] == label),
        'target_clips': sum(label in clip['events'] for clip in clips if clip['label'] == label)}


def choose_cut(experiments, baseline, label):
    options = [{'threshold': None, **label_counts(baseline, label)}]
    options.extend({'threshold': experiment['summary']['threshold'], **label_counts(experiment['clips'], label)} for experiment in experiments)
    return max(options, key=lambda row: (-row['false_clips'], row['single_target_clips'], row['target_clips'],
        row['threshold'] is None, -abs((row['threshold'] if row['threshold'] is not None else .7) - .7)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cohort = json.loads(args.manifest.read_text())
    assert {row['signer'] for row in cohort}.issubset(CALIBRATION_SIGNERS), 'No test signers may select thresholds'
    assert args.selected.resolve().is_relative_to(ROOT / 'data/evaluation')
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    profiles = sorted(args.profiles.glob('epoch-*/calibration.json'))
    assert profiles
    args.work.mkdir(parents=True, exist_ok=True)
    baseline_path = args.work / 'baseline.json'
    with (args.work / 'baseline.log').open('w') as log, redirect_stdout(log):
        evaluate_focus.main(['--traces', str(args.traces), '--manifest', str(args.manifest), '--model-dir', str(profiles[0].parent),
            '--base-only', '--short-stride', '2', '--output', str(baseline_path)])
    baseline = json.loads(baseline_path.read_text())['experiments'][0]['clips']
    candidates = []
    report = {'method': __doc__, 'calibration_clips': len(cohort), 'calibration_manifest_sha256': manifest_sha,
        'complete': False, 'planned_checkpoints': len(profiles), 'caveat': 'Calibration selects candidates only. Full holdout and real-time camera checks remain required.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for number, path in enumerate(profiles, 1):
        previous = json.loads(path.read_text())
        assert previous['manifest_sha256'] == manifest_sha and previous['clips'] == len(cohort)
        choices = {label: choose_cut(previous['experiments'], baseline, label) for label in FOCUS}
        assert all(row['false_clips'] == 0 for row in choices.values()), 'Baseline already emits a wrong word; threshold recovery cannot fix it'
        directory = args.work / path.parent.name
        directory.mkdir(parents=True, exist_ok=True)
        for name in ('focus_classifier.onnx', 'focus_labels.json'):
            shutil.copy2(path.parent / name, directory / name)
        metadata = json.loads((path.parent / 'manifest.json').read_text())
        metadata.update({'focus_threshold': .7, 'short_stride_frames': 2,
            'recover_labels': [label for label in FOCUS if choices[label]['threshold'] is not None],
            'focus_thresholds': {label: choices[label]['threshold'] for label in FOCUS if choices[label]['threshold'] is not None},
            'selection': 'Per-label candidate; joint calibration replay and release gates required.',
            'global_profiles_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        (directory / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
        with (directory / 'calibration.log').open('w') as log, redirect_stdout(log):
            evaluate_focus.main(['--traces', str(args.traces), '--manifest', str(args.manifest), '--model-dir', str(directory),
                '--production-only', '--output', str(directory / 'calibration.json')])
        joint = json.loads((directory / 'calibration.json').read_text())['experiments'][0]['summary']
        candidates.append({'epoch': int(path.parent.name.split('-')[-1]), 'directory': str(directory), 'choices': choices, 'summary': joint})
        candidates.sort(key=candidate_rank, reverse=True)
        report.update({'evaluated_checkpoints': number, 'candidates': candidates})
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        best = candidates[0]
        print(json.dumps({'checkpoints': number, 'planned': len(profiles), 'best_epoch': best['epoch'],
            'exact': best['summary']['focus_exact'], 'targets': best['summary']['focus_total'], 'wrong_events': best['summary']['wrong_events']}), flush=True)
    best = candidates[0]
    origin = Path(best['directory'])
    args.selected.mkdir(parents=True, exist_ok=True)
    for name in ('focus_classifier.onnx', 'focus_labels.json'):
        shutil.copy2(origin / name, args.selected / name)
    metadata = json.loads((origin / 'manifest.json').read_text())
    metadata.update({'selection': 'Checkpoint and per-label cuts selected with joint calibration replay. Not released.',
        'calibration_summary': best['summary'], 'calibration_manifest_sha256': manifest_sha})
    (args.selected / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    report.update({'complete': True, 'selected_candidate': best, 'selected_directory': str(args.selected)})
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__': main()
