"""Compare committed model and segmenter versions without changing the checkout."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'services/ml'))
from app.segmenter import SignSegmenter  # noqa: E402
from train import load, split_by_signer  # noqa: E402


def git_bytes(*args):
    return subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}', *args], cwd=ROOT)


def snapshot(ref: str):
    base = ROOT / 'data/evaluation/history' / ref
    for name in ('ml/feature_spec.json', 'ml/asl/artifacts/labels.json',
                 'ml/asl/artifacts/sign_classifier.onnx', 'services/ml/app/features.py',
                 'services/ml/app/segmenter.py'):
        target = base / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(git_bytes('show', f'{ref}:{name}'))
    package = f'history_{ref}'
    module = types.ModuleType(package)
    module.__path__ = [str(base / 'services/ml/app')]
    sys.modules[package] = module
    name = package + '.segmenter'
    source = importlib.util.spec_from_file_location(name, base / 'services/ml/app/segmenter.py')
    module = importlib.util.module_from_spec(source)
    source.loader.exec_module(module)
    return base, module.SignSegmenter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=ROOT / 'data/evaluation/camera-final-hand-order')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/evaluation/history-baselines.json')
    args = parser.parse_args()
    X, y, signers, labels = load('citizen_vocab', merge=True)
    _, validation = split_by_signer(signers, y, .2, 0)
    traces = [json.loads(path.read_text()) for path in sorted(args.traces.glob('*.json'))]
    assert len(validation) == 588 and len(traces) >= 8, 'Expected the documented baseline cohort'
    report = {'method': 'Historical files extracted byte-for-byte with git show; current checkout untouched. Same prepared signer holdout and recorded warmed browser landmarks.',
              'caveat': 'Historical clip replay claims are commit descriptions, not independently verified camera results. Legacy pretraining exclusion unverified.', 'versions': []}
    for ref in ('d37bc58', 'f59be0f', '7578d56'):
        base, HistoricalSegmenter = snapshot(ref)
        model = base / 'ml/asl/artifacts/sign_classifier.onnx'
        names = json.loads((model.parent / 'labels.json').read_text())
        assert names == labels, 'Historical vocabulary changed; do not compare unmatched indices'
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        logits = session.run(None, {input_name: X[validation]})[0]
        version = {'ref': ref, 'sha': git_bytes('rev-parse', ref).decode().strip(),
                   'model_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
                   'prepared_correct': int((logits.argmax(1) == y[validation]).sum()),
                   'prepared_clips': len(validation), 'camera': {}}
        for policy, factory in (('historical_stream', HistoricalSegmenter), ('current_stream', SignSegmenter)):
            results = []
            for clip in traces:
                segmenter = factory()
                events = []
                for frame in clip['landmarks']:
                    if frame.get('type') == 'reset':
                        segmenter.reset()
                        continue
                    window = segmenter.push(frame['lm']) if policy == 'historical_stream' else segmenter.push(frame['lm'], frame['timestampMs'])
                    if window is None:
                        continue
                    scores = session.run(None, {input_name: window['window'][None].astype(np.float32)})[0][0].astype(np.float64)
                    probability = np.exp(scores - scores.max())
                    probability /= probability.sum()
                    order = np.argsort(-probability)
                    label, confidence = names[order[0]], float(probability[order[0]])
                    accepted = segmenter.accept(label, confidence) if policy == 'historical_stream' else segmenter.accept(label, confidence, float(probability[order[0]] - probability[order[1]]), window_frames=window['frames'])
                    if accepted:
                        events.append(label)
                results.append({'file': clip['file'], 'label': clip['label'], 'unknown': clip.get('unknown', False), 'events': events,
                                'correct': clip['label'] in events, 'wrong': [event for event in events if event != clip['label']]})
            version['camera'][policy] = {'supported_correct': sum(item['correct'] for item in results if not item['unknown']),
                'supported': sum(not item['unknown'] for item in results), 'wrong_events': sum(len(item['wrong']) for item in results),
                'unknown_false_activations': sum(bool(item['events']) for item in results if item['unknown']), 'clips': results}
        report['versions'].append(version)
        print(json.dumps({key: value for key, value in version.items() if key != 'camera'}), flush=True)
        print(json.dumps({policy: {key: value for key, value in result.items() if key != 'clips'} for policy, result in version['camera'].items()}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
