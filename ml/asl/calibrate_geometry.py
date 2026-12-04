"""Calibrate restricted hand-geometry recovery using calibration signers only."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from itertools import product
from pathlib import Path
import shutil

from calibrate_stream_checkpoints import candidate_rank
import evaluate_focus
from stream_dataset import CALIBRATION_SIGNERS, ROOT


def rank(candidate):
    sandwich = candidate.get('sandwich_threshold')
    return (*candidate_rank(candidate), sandwich is None, sandwich if sandwich is not None else 1,
        -abs(candidate['four_threshold'] - .6) - abs(candidate['other_veto'] - .9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--four-thresholds', type=float, nargs='+', default=[.5, .55, .6, .65, .7])
    parser.add_argument('--other-vetoes', type=float, nargs='+', default=[.7, .8, .9, .95])
    parser.add_argument('--sandwich-thresholds', type=float, nargs='+')
    args = parser.parse_args()
    cohort = json.loads(args.manifest.read_text())
    assert cohort and {row['signer'] for row in cohort}.issubset(CALIBRATION_SIGNERS), 'Test signer cannot tune recovery thresholds'
    assert args.selected.resolve().is_relative_to(ROOT / 'data/evaluation')
    context = json.loads((args.context / 'manifest.json').read_text())
    geometry = json.loads((args.geometry / 'manifest.json').read_text())
    assert geometry['shape_only'] and geometry['recover_labels'] == ['two', 'four']
    assert geometry['labels'] == context['labels']
    model_sha = hashlib.sha256((args.geometry / 'focus_classifier.onnx').read_bytes()).hexdigest()
    assert geometry['model_sha256'] == model_sha
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    candidates = []
    report = {'method': __doc__, 'calibration_clips': len(cohort), 'complete': False,
        'calibration_manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'caveat': 'Calibration candidate only. Full holdout and real-time camera verification required before production.'}
    for four, veto, sandwich in product(args.four_thresholds, args.other_vetoes, [None, *(args.sandwich_thresholds or [])]):
        directory = args.work / (f'four-{four}-veto-{veto}' + (f'-sandwich-{sandwich}' if sandwich is not None else ''))
        directory.mkdir(parents=True, exist_ok=True)
        for name in ('focus_classifier.onnx', 'focus_labels.json'):
            shutil.copy2(args.context / name, directory / name)
        shutil.copy2(args.geometry / 'focus_classifier.onnx', directory / 'geometry_classifier.onnx')
        thresholds = {'two': .85, 'four': four}
        if sandwich is not None:
            thresholds['sandwich'] = sandwich
        metadata = dict(context)
        metadata.update({'selection': 'Unreleased calibration candidate with restricted hand-geometry recovery.',
            'geometry': {'model_sha256': model_sha, 'labels': geometry['labels'], 'thresholds': thresholds,
                'other_veto': veto, 'shape_only': True, 'checkpoint_epoch': geometry['best_epoch'],
                'training_manifest_sha256': hashlib.sha256((args.geometry / 'manifest.json').read_bytes()).hexdigest()}})
        (directory / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
        with (directory / 'calibration.log').open('w') as log, redirect_stdout(log):
            evaluate_focus.main(['--traces', str(args.traces), '--manifest', str(args.manifest), '--model-dir', str(directory),
                '--production-only', '--output', str(directory / 'calibration.json')])
        summary = json.loads((directory / 'calibration.json').read_text())['experiments'][0]['summary']
        candidates.append({'epoch': context['checkpoint_epoch'], 'directory': str(directory), 'four_threshold': four,
            'other_veto': veto, 'sandwich_threshold': sandwich, 'summary': summary})
        candidates.sort(key=rank, reverse=True)
        report['candidates'] = candidates
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        best = candidates[0]
        print(json.dumps({'profiles': len(candidates), 'four_threshold': best['four_threshold'], 'other_veto': best['other_veto'],
            'sandwich_threshold': best['sandwich_threshold'], 'exact': best['summary']['focus_exact'],
            'targets': best['summary']['focus_total'], 'wrong_events': best['summary']['wrong_events']}), flush=True)
    best = candidates[0]
    origin = Path(best['directory'])
    args.selected.mkdir(parents=True, exist_ok=True)
    for name in ('focus_classifier.onnx', 'focus_labels.json', 'geometry_classifier.onnx'):
        shutil.copy2(origin / name, args.selected / name)
    metadata = json.loads((origin / 'manifest.json').read_text())
    metadata.update({'selection': 'Selected using calibration videos only. Not released.', 'calibration_summary': best['summary']})
    (args.selected / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    report.update({'complete': True, 'selected_candidate': best, 'selected_directory': str(args.selected)})
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__': main()
