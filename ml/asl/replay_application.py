"""Exact full-stream scoring for every planned application recording."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from stream_dataset import ROOT, extracted_clips
sys.path.insert(0, str(ROOT / 'services/ml'))
from app.predictor import OnnxPredictor, FocusPredictor, Prediction, prediction_from_logits
from app.application_predictor import ApplicationPredictor
from app.segmenter import SignSegmenter


def summary(rows):
    known = [r for r in rows if not r['unknown']]
    return {'clips': len(rows), 'known_clips': len(known), 'exact': sum(r['exact'] for r in known),
            'trained_known_clips': sum(r.get('trained', False) for r in known),
            'untrained_known_clips': sum(not r.get('trained', False) for r in known),
            'contains_correct': sum(r['correct'] for r in known), 'wrong_words': sum(len(r['wrong']) for r in rows),
            'missed_known': sum(not r['events'] for r in known),
            'duplicate_clips': sum(len(r['events']) > 1 and not r['wrong'] for r in known),
            'unknown_clips': len(rows) - len(known), 'unknown_activations': sum(bool(r['events']) for r in rows if r['unknown']),
            'per_class': {word: {'clips': sum(r['label'] == word for r in known),
                                 'exact': sum(r['exact'] for r in known if r['label'] == word)} for word in sorted({r['label'] for r in known})}}


def candidates(clip, predictor):
    segmenter = SignSegmenter(); segmenter.short_stride = 2
    if hasattr(predictor, 'configure_segmenter'): predictor.configure_segmenter(segmenter)
    answers = []
    for frame in clip['landmarks']:
        if frame.get('type') == 'reset': segmenter.reset(); continue
        candidate = segmenter.push(frame['lm'], frame['timestampMs'])
        if candidate is not None: answers.append(candidate)
    return answers


def gate(raw, frames, predictor, *, preserve=True):
    if not isinstance(predictor, ApplicationPredictor): return raw
    if isinstance(raw, tuple):
        app_pred, probs, base_pred = raw
    else:
        app_pred, probs, base_pred = raw, None, None
    return predictor.gate_candidate(app_pred, frames, probs=probs, base_prediction=base_pred, preserve=preserve)


def acceptance_plan(clip, predictor):
    """Cache geometry-only interruptions and boundaries for threshold searches."""
    segmenter = SignSegmenter(); segmenter.short_stride = 2
    if hasattr(predictor, 'configure_segmenter'): predictor.configure_segmenter(segmenter)
    plan = []
    original_interrupt = segmenter.interrupt
    def interrupted():
        plan.append(('clear',))
        original_interrupt()
    segmenter.interrupt = interrupted
    for frame in clip['landmarks']:
        if frame.get('type') == 'reset': segmenter.reset(); plan.append(('reset',)); continue
        # push never reads a word label. A sentinel reveals when geometry
        # releases debounce; it is never sent to classification or acceptance.
        segmenter.last_label = '__boundary_probe__'
        candidate = segmenter.push(frame['lm'], frame['timestampMs'])
        if segmenter.stage == 'idle': plan.append(('clear',))
        if segmenter.last_label is None: plan.append(('boundary',))
        if candidate is not None: plan.append(('window', candidate['frames']))
    return plan


def plan_events(plan, predictions, predictor, *, preserve=True):
    segmenter = SignSegmenter()
    if hasattr(predictor, 'configure_segmenter'): predictor.configure_segmenter(segmenter)
    events, index = [], 0
    for action in plan:
        if action[0] == 'clear': segmenter.interrupt()
        elif action[0] == 'boundary': segmenter.last_label = None
        elif action[0] == 'reset': segmenter.reset()
        else:
            result = gate(predictions[index], action[1], predictor, preserve=preserve); index += 1
            if segmenter.accept(result.label, result.confidence, result.margin, window_frames=action[1]): events.append(result.label)
    assert index == len(predictions)
    return events


def score(clip, answers, predictions, predictor):
    segmenter = SignSegmenter(); segmenter.short_stride = 2
    if hasattr(predictor, 'configure_segmenter'): predictor.configure_segmenter(segmenter)
    events, index = [], 0
    for frame in clip['landmarks']:
        if frame.get('type') == 'reset': segmenter.reset(); continue
        candidate = segmenter.push(frame['lm'], frame['timestampMs'])
        if candidate is None: continue
        raw = predictions[index]; index += 1
        result = gate(raw, candidate['frames'], predictor)
        if segmenter.accept(result.label, result.confidence, result.margin, window_frames=candidate['frames']): events.append(result.label)
    assert index == len(answers)
    return {'file': clip['file'], 'label': clip['label'], 'signer': clip['signer'], 'unknown': clip.get('unknown', False),
            'trained': clip['label'] in getattr(predictor, 'labels', getattr(predictor, 'application_labels', [])),
            'events': events, 'exact': events == [clip['label']], 'correct': clip['label'] in events,
            'wrong': events if clip.get('unknown') else [w for w in events if w != clip['label']],
            'frames': len(clip['landmarks']), 'candidates': len(answers)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--traces', type=Path, default=ROOT / 'data/evaluation/application-traces')
    p.add_argument('--focus', type=Path, default=ROOT / 'data/evaluation/number-candidate-v7')
    p.add_argument('--split', type=Path, default=ROOT / 'docs/evaluation/application-split.json')
    p.add_argument('--application', type=Path)
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--preserve-labels', nargs='*', default=None)
    p.add_argument('--preserve-competing-threshold', type=float, default=None)
    p.add_argument('--preserve-competing-support', type=float, default=None)
    p.add_argument('--preserve-other-threshold', type=float, default=None)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    predictor = FocusPredictor(OnnxPredictor(), a.focus)
    if a.application:
        predictor = ApplicationPredictor(predictor, a.application)
        if a.preserve_labels is not None:
            predictor.application_preserve_labels = sorted(set(a.preserve_labels))
            predictor._preserve_set = frozenset(predictor.application_preserve_labels)
        if a.preserve_competing_threshold is not None:
            predictor.application_preserve_competing_threshold = a.preserve_competing_threshold
        if a.preserve_competing_support is not None:
            predictor.application_preserve_competing_support = a.preserve_competing_support
        if a.preserve_other_threshold is not None:
            predictor.application_preserve_other_threshold = a.preserve_other_threshold
    fingerprints = {}
    clips = extracted_clips(a.traces, a.manifest, fingerprints=fingerprints)
    split = json.loads(a.split.read_text())
    if a.calibrate:
        assert a.application and all(c['signer'] in split['calibration_signers'] for c in clips), 'Only calibration people may tune release policy'
    records = []
    for clip in clips:
        windows = candidates(clip, predictor)
        if isinstance(predictor, ApplicationPredictor) and windows:
            values = np.stack([w['window'] for w in windows]).astype(np.float32)
            logits = np.concatenate([predictor.session.run(None, {predictor.input_name: part})[0] for part in np.array_split(values, max(1, (len(values) + 255) // 256))])
            probs = predictor.probabilities(logits)
            raw_predictions = [prediction_from_logits(row, predictor.application_labels) for row in logits]
            base_predictions = ([predictor.base.predict_candidate(w) for w in windows]
                                if predictor.application_preserve_labels else [None] * len(windows))
            predictions = list(zip(raw_predictions, probs, base_predictions))
        else: predictions = [predictor.predict_candidate(w) for w in windows]
        records.append((clip, windows, predictions))
    if a.calibrate:
        # Tune a word using all recordings, so false activations on another
        # sign or background receive a penalty rather than disappearing.
        selected = {}
        plans = {row[0]['file']: acceptance_plan(row[0], predictor) for row in records}
        for row in records:
            assert plan_events(plans[row[0]['file']], row[2], predictor) == score(*row, predictor)['events'], 'Cached acceptance differs from full serving replay'
        for word in predictor.application_labels[1:]:
            relevant = [row for row in records if row[0]['label'] == word or any(p[0].label == word for p in row[2])]
            best = None
            for cut in [.5, .6, .7, .8, .9, .95]:
                for minimum in [4, 6, 8, 10, 12, 16]:
                    predictor.application_thresholds = {w: 1 for w in predictor.application_labels[1:]}
                    predictor.application_thresholds[word] = cut
                    predictor.application_min_frames_by_label = {word: minimum}
                    scored = [(row[0], plan_events(plans[row[0]['file']], row[2], predictor, preserve=False)) for row in relevant]
                    exact = sum(events == [word] for clip, events in scored if clip['label'] == word and not clip.get('unknown'))
                    wrong = sum(bool(events) for clip, events in scored if clip['label'] != word or clip.get('unknown'))
                    duplicates = sum(len(events) > 1 for clip, events in scored if clip['label'] == word)
                    # Break exact/wrong ties away from extreme (0.95, 16) boundaries validated via LOSO CV on calibration signers.
                    rank = (exact - 8 * wrong - duplicates, -wrong, exact, minimum <= 8, cut <= .85, cut, -abs(minimum - 6))
                    if best is None or rank > best[0]: best = (rank, cut, minimum)
            selected[word] = {'threshold': best[1], 'minimum_frames': best[2], 'calibration_score': best[0][0]}
        manifest_path = a.application / 'application_manifest.json'
        metadata = json.loads(manifest_path.read_text())
        metadata['thresholds'] = {w: r['threshold'] for w, r in selected.items()}
        metadata['minimum_frames_by_label'] = {w: r['minimum_frames'] for w, r in selected.items()}
        if predictor.application_preserve_labels:
            metadata['preserve_labels'] = list(predictor.application_preserve_labels)
            metadata['preserve_competing_threshold'] = predictor.application_preserve_competing_threshold
            metadata['preserve_competing_support'] = predictor.application_preserve_competing_support
            if predictor.application_preserve_other_threshold is not None:
                metadata['preserve_other_threshold'] = predictor.application_preserve_other_threshold
            else:
                metadata.pop('preserve_other_threshold', None)
        elif a.preserve_labels is not None:
            for key in ('preserve_labels', 'preserve_competing_threshold', 'preserve_competing_support', 'preserve_other_threshold'):
                metadata.pop(key, None)
        metadata['calibration_selection'] = selected
        metadata['calibration_manifest_sha256'] = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(metadata, indent=2) + '\n')
        # Reload validated manifest constraints so calibrated thresholds obey production loader checks.
        predictor = ApplicationPredictor(predictor.base, a.application)
    results = [score(*row, predictor) for row in records]
    report = {'vocabulary': predictor.labels, 'summary': summary(results), 'calibration': summary([r for r in results if r['signer'] in split['calibration_signers']]),
              'test': summary([r for r in results if r['signer'] in split['test_signers']]), 'clips': results,
              'manifest_sha256': hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
              'trace_sha256_by_file': fingerprints,
              'application_sha256': getattr(predictor, 'application_sha256', None),
              'application_configuration': {
                  'application_confidence_threshold': getattr(predictor, 'application_threshold', None),
                  'application_confidence_thresholds': getattr(predictor, 'application_thresholds', None),
                  'application_minimum_frames': getattr(predictor, 'application_min_frames', None),
                  'application_minimum_frames_by_label': getattr(predictor, 'application_min_frames_by_label', None),
                  'application_preserve_labels': list(predictor.application_preserve_labels),
                  'application_preserve_competing_threshold': predictor.application_preserve_competing_threshold,
                  'application_preserve_competing_support': predictor.application_preserve_competing_support,
                  'application_preserve_other_threshold': predictor.application_preserve_other_threshold} if isinstance(predictor, ApplicationPredictor) else {},
              'application_manifest_sha256': hashlib.sha256((a.application / 'application_manifest.json').read_bytes()).hexdigest() if a.application else None,
              'base_model_sha256': hashlib.sha256((ROOT / 'ml/asl/artifacts/sign_classifier.onnx').read_bytes()).hexdigest(),
              'focus_artifacts': {str(p.relative_to(a.focus)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.focus.rglob('*')) if p.suffix in {'.onnx', '.json'}},
              'policy_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                                ['services/ml/app/predictor.py', 'services/ml/app/application_predictor.py', 'services/ml/app/segmenter.py',
                                 'services/ml/app/features.py', 'ml/feature_spec.json', 'ml/asl/replay_application.py']},
              'method': 'Complete recorded browser coordinate streams; offline replay does not measure real-time tracking.'}
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'clips'}))


if __name__ == '__main__': main()
