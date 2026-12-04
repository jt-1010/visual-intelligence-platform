"""Compare retained checkpoints on calibration signers only; never promote production."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
from pathlib import Path
import shutil

import evaluate_focus
import export_stream_checkpoint
from stream_dataset import CALIBRATION_SIGNERS, FOCUS, ROOT


def candidate_rank(candidate):
    summary = candidate['summary']
    recalls = [summary['per_class'][label]['exact'] / summary['per_class'][label]['clips'] for label in FOCUS]
    return (-summary['wrong_events'], min(recalls) + .25 * sum(recalls) / len(recalls),
            summary['focus_exact'], -abs(summary['threshold'] - .7), -candidate['epoch'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cohort = json.loads(args.manifest.read_text())
    assert cohort and {row['signer'] for row in cohort}.issubset(CALIBRATION_SIGNERS), 'Test signers cannot be used for calibration'
    assert set(FOCUS).issubset({row['label'] for row in cohort}), 'Calibration needs every target class'
    assert args.selected.resolve().is_relative_to(ROOT / 'data/evaluation'), 'Selection must remain in the experimental data directory'
    assert (args.run / 'model_source.py').read_text() == (ROOT / 'ml/asl/train_focus.py').read_text(), 'Model implementation changed since training'
    checkpoints = sorted((args.run / 'checkpoints').glob('epoch-*.pt'))
    assert checkpoints, 'No retained checkpoints to calibrate'
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
              for name in ('services/ml/app/predictor.py', 'services/ml/app/segmenter.py', 'ml/feature_spec.json')}
    evaluator_sha = hashlib.sha256(Path(evaluate_focus.__file__).read_bytes()).hexdigest()
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    base_sha = hashlib.sha256((ROOT / 'ml/asl/artifacts/sign_classifier.onnx').read_bytes()).hexdigest()
    candidates = []
    report = {'method': __doc__, 'calibration_signers': sorted(CALIBRATION_SIGNERS), 'calibration_clips': len(cohort),
        'manifest_sha256': manifest_sha, 'planned_checkpoints': len(checkpoints), 'complete': False,
        'caveat': 'Regression/holdout calibration, not an untouched prospective trial. No production release implied.'}
    for number, checkpoint in enumerate(checkpoints, 1):
        directory = args.work / checkpoint.stem
        result_file = directory / 'calibration.json'
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        cached = None
        if result_file.is_file() and (directory / 'manifest.json').is_file() and (directory / 'focus_classifier.onnx').is_file():
            previous = json.loads(result_file.read_text())
            metadata = json.loads((directory / 'manifest.json').read_text())
            if (metadata.get('checkpoint_sha256') == checkpoint_sha and previous.get('policy_sha256') == policy
                    and previous.get('evaluator_sha256') == evaluator_sha and previous.get('manifest_sha256') == manifest_sha
                    and previous.get('base_sha256') == base_sha and previous.get('focus_sha256') == metadata.get('model_sha256')
                    and metadata.get('model_sha256') == hashlib.sha256((directory / 'focus_classifier.onnx').read_bytes()).hexdigest()):
                cached = previous
        if cached is None:
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / 'calibration.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
                export_stream_checkpoint.main(['--run', str(args.run), '--checkpoint', str(checkpoint), '--output', str(directory)])
                evaluate_focus.main(['--traces', str(args.traces), '--manifest', str(args.manifest), '--model-dir', str(directory),
                    '--short-stride', '2', '--output', str(result_file)])
            cached = json.loads(result_file.read_text())
        epoch = int(checkpoint.stem.split('-')[-1])
        for experiment in cached['experiments']:
            candidates.append({'epoch': epoch, 'directory': str(directory), 'summary': experiment['summary']})
        candidates.sort(key=candidate_rank, reverse=True)
        report.update({'evaluated_checkpoints': number, 'candidates': candidates})
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        best = candidates[0]
        print(json.dumps({'checkpoints': number, 'planned': len(checkpoints), 'best_epoch': best['epoch'],
            'best_threshold': best['summary']['threshold'], 'exact': best['summary']['focus_exact'],
            'targets': best['summary']['focus_total'], 'wrong_events': best['summary']['wrong_events']}), flush=True)
    best = candidates[0]
    origin = Path(best['directory'])
    args.selected.mkdir(parents=True, exist_ok=True)
    for name in ('focus_classifier.onnx', 'focus_labels.json'):
        shutil.copy2(origin / name, args.selected / name)
    selected = json.loads((origin / 'manifest.json').read_text())
    selected.update({'selection': 'Checkpoint and confidence selected using calibration videos only; full holdout and real-time camera gates remain mandatory.',
        'focus_threshold': best['summary']['threshold'], 'short_stride_frames': 2,
        'calibration_summary': best['summary'], 'calibration_manifest_sha256': manifest_sha,
        'calibration_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    (args.selected / 'manifest.json').write_text(json.dumps(selected, indent=2) + '\n')
    report.update({'complete': True, 'selected_candidate': best, 'selected_directory': str(args.selected)})
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__': main()
