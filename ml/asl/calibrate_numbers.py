"""Select number consensus cuts on calibration people, then save an unreleased bundle."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
import sys

from stream_dataset import CALIBRATION_SIGNERS, FOCUS, ROOT, extracted_clips
from evaluate_focus import CachedSession, summarize

sys.path.insert(0, str(ROOT / 'services/ml'))
from app.predictor import FocusPredictor, OnnxPredictor
from app.segmenter import SignSegmenter


def replay(predictor, clips):
    results = []
    for clip in clips:
        segmenter = SignSegmenter()
        segmenter.short_stride = predictor.short_stride
        events = []
        for frame in clip['landmarks']:
            if frame.get('type') == 'reset': segmenter.reset(); continue
            candidate = segmenter.push(frame['lm'], frame['timestampMs'])
            if candidate is None: continue
            prediction = predictor.predict_candidate(candidate)
            if segmenter.accept(prediction.label, prediction.confidence, prediction.margin, window_frames=candidate['frames']):
                events.append(prediction.label)
        results.append({'file': clip['file'], 'label': clip['label'], 'signer': clip['signer'],
            'unknown': clip.get('unknown', False), 'events': events,
            'exact': events == [clip['label']], 'correct': clip['label'] in events,
            'wrong': [label for label in events if label != clip['label']]})
    return results


def rank(profile):
    summary = profile['summary']
    recall = [summary['per_class'][label]['exact'] / summary['per_class'][label]['clips'] for label in FOCUS]
    return (-summary['wrong_events'], -profile['lost_baseline_clips'], min(recall), summary['focus_exact'],
        profile['number_threshold'] + profile['geometry_threshold'] + profile['sandwich_threshold'],
        not profile['geometry_sandwich'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--traces', type=Path, default=ROOT / 'data/evaluation/number-lab-dataset/evaluation')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'docs/evaluation/number-calibration-manifest.json')
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-specialist', type=Path)
    parser.add_argument('--number-cuts', type=float, nargs='+', default=[.6, .7, .8, .9])
    parser.add_argument('--geometry-cuts', type=float, nargs='+', default=[.6, .75, .9])
    parser.add_argument('--sandwich-cuts', type=float, nargs='+', default=[.5, .65, .8])
    args = parser.parse_args()
    assert all(.4 <= value <= 1 for value in [*args.number_cuts, *args.geometry_cuts, *args.sandwich_cuts]), 'Invalid confidence cut'
    assert args.selected.resolve().is_relative_to(ROOT / 'data/evaluation'), 'Calibration must not replace production'
    clips = extracted_clips(args.traces, args.manifest)
    assert clips and {clip['signer'] for clip in clips}.issubset(CALIBRATION_SIGNERS), 'Test people cannot select thresholds'
    assert set(FOCUS).issubset({clip['label'] for clip in clips}), 'Calibration needs every trained target'
    context = json.loads((args.context / 'manifest.json').read_text())
    geometry = json.loads((args.geometry / 'manifest.json').read_text())
    assert context['labels'] == geometry['labels'] and geometry['shape_only'], 'Incompatible model heads'
    assert not set(context['train_signers']) & CALIBRATION_SIGNERS
    assert not set(geometry['train_signers']) & CALIBRATION_SIGNERS
    args.selected.mkdir(parents=True, exist_ok=True)
    for filename in ('focus_classifier.onnx', 'focus_labels.json'):
        shutil.copy2(args.context / filename, args.selected / filename)
    shutil.copy2(args.geometry / 'focus_classifier.onnx', args.selected / 'geometry_classifier.onnx')
    geometry_sha = hashlib.sha256((args.selected / 'geometry_classifier.onnx').read_bytes()).hexdigest()
    metadata = {**context, 'background_veto': True, 'number_consensus': True, 'short_stride_frames': 2,
        'calibration_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'policy_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
            'services/ml/app/predictor.py', 'services/ml/app/segmenter.py', 'ml/feature_spec.json')},
        'geometry': {'model_sha256': geometry_sha, 'labels': geometry['labels'], 'thresholds': {'two': .9},
            'other_veto': .9, 'training_manifest_sha256': hashlib.sha256((args.geometry / 'manifest.json').read_bytes()).hexdigest()},
        'selection': 'Unreleased number calibration candidate.'}
    if args.base_specialist:
        legacy = args.selected / 'legacy'
        legacy.mkdir(exist_ok=True)
        for filename in ('focus_classifier.onnx', 'focus_labels.json', 'geometry_classifier.onnx'):
            shutil.copy2(args.base_specialist / filename, legacy / filename)
        preserved = json.loads((args.base_specialist / 'manifest.json').read_text())
        preserved['number_consensus'] = True
        preserved['geometry']['thresholds']['seven'] = .9
        (legacy / 'manifest.json').write_text(json.dumps(preserved, indent=2) + '\n')
        metadata.update(base_specialist=True, extension_only=True, background_veto=False,
            recover_labels=['zero', 'eleven', 'hundred'])
    metadata_path = args.selected / 'manifest.json'
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    base = OnnxPredictor()
    base.session = CachedSession(base.session)
    previous = FocusPredictor(base, ROOT / 'ml/asl/artifacts/focus')
    baseline = replay(previous, clips)
    previously_correct = {clip['file'] for clip in baseline if clip['exact']}
    candidate = FocusPredictor(base, args.selected)
    head = candidate
    while isinstance(head, FocusPredictor):
        head.focus_session = CachedSession(head.focus_session)
        if head.geometry_session is not None: head.geometry_session = CachedSession(head.geometry_session)
        head = head.base
    numbers = [label for label in FOCUS if label != 'sandwich']
    profiles = []
    report = {'method': __doc__, 'complete': False, 'calibration_clips': len(clips),
        'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'baseline_summary': summarize(baseline, previous.focus_threshold), 'profiles': profiles,
        'caveat': 'Calibration people select cuts. This is not a test-set accuracy claim or a production release.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for number_cut, geometry_cut, sandwich_cut, geometry_sandwich in product(
        args.number_cuts, args.geometry_cuts, [.8] if args.base_specialist else args.sandwich_cuts,
        [False] if args.base_specialist else [False, True]):
        candidate.focus_threshold = number_cut
        candidate.focus_thresholds = {} if args.base_specialist else {'sandwich': sandwich_cut}
        candidate.geometry_thresholds = {label: geometry_cut for label in numbers}
        if geometry_sandwich and not args.base_specialist: candidate.geometry_thresholds['sandwich'] = .9
        results = replay(candidate, clips)
        profile = {'number_threshold': number_cut, 'geometry_threshold': geometry_cut,
            'sandwich_threshold': sandwich_cut, 'geometry_sandwich': geometry_sandwich,
            'lost_baseline_clips': sum(clip['file'] in previously_correct and not clip['exact'] for clip in results),
            'summary': summarize(results, number_cut)}
        profiles.append(profile)
        report['selected'] = max(profiles, key=rank)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        best = report['selected']
        print(json.dumps({'profiles': len(profiles), 'exact': best['summary']['focus_exact'],
            'targets': best['summary']['focus_total'], 'wrong': best['summary']['wrong_events'],
            'lost': best['lost_baseline_clips'], 'number_cut': best['number_threshold'],
            'geometry_cut': best['geometry_threshold'], 'sandwich_cut': best['sandwich_threshold']}), flush=True)
    selected = max(profiles, key=rank)
    metadata.update({'focus_threshold': selected['number_threshold'],
        'focus_thresholds': {} if args.base_specialist else {'sandwich': selected['sandwich_threshold']},
        'calibration_summary': selected['summary'], 'calibration_manifest_sha256': report['manifest_sha256'],
        'selection': 'Cuts selected only on calibration people. Full held-out stream/video gates still required.'})
    metadata['geometry']['thresholds'] = {label: selected['geometry_threshold'] for label in numbers}
    if selected['geometry_sandwich'] and not args.base_specialist: metadata['geometry']['thresholds']['sandwich'] = .9
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    report.update(complete=True, selected=selected)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__': main()
