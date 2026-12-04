"""Compare the specialist's stream decisions on recorded browser landmarks."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'services/ml'))
from app.segmenter import SignSegmenter
from app.predictor import FocusPredictor, OnnxPredictor, prediction_from_logits
from app.features import spec
from stream_dataset import CALIBRATION_SIGNERS, FOCUS


class CachedSession:
    """Reuse real, stateless ONNX results when only the acceptance threshold changes."""
    def __init__(self, session):
        self.session = session
        self.cache = {}

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, outputs, feeds):
        key = (tuple(outputs) if outputs else None, tuple((name, value.dtype.str, value.shape, value.tobytes()) for name, value in sorted(feeds.items())))
        if key not in self.cache:
            self.cache[key] = self.session.run(outputs, feeds)
        return self.cache[key]


def summarize(results, threshold):
    focus = [clip for clip in results if clip['label'] in FOCUS]
    return {'threshold': threshold, 'clips': len(results),
        'correct': sum(c['correct'] for c in results), 'supported': sum(not c['unknown'] for c in results),
        'focus_correct': sum(c['correct'] for c in focus), 'focus_exact': sum(c['exact'] for c in focus), 'focus_total': len(focus),
        'unknown': sum(c['unknown'] for c in results),
        'unknown_false_activations': sum(bool(c['events']) for c in results if c['unknown']),
        'wrong_events': sum(len(c['wrong']) for c in results),
        'per_class': {label: {'clips': sum(c['label'] == label for c in results),
            'correct': sum(c['correct'] for c in results if c['label'] == label),
            'exact': sum(c['exact'] for c in results if c['label'] == label)}
            for label in sorted({c['label'] for c in results if not c['unknown']})}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=ROOT / 'data/evaluation/camera-final-hand-order')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'data/evaluation/focus')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/evaluation/focus-camera-comparison.json')
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--y-scale', type=float, default=1)
    parser.add_argument('--shape-dir', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--base-only', action='store_true')
    parser.add_argument('--production-only', action='store_true')
    parser.add_argument('--motion-threshold', type=float)
    parser.add_argument('--short-stride', type=int)
    args = parser.parse_args(argv)
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    base_predictor = OnnxPredictor()
    serving_predictor = FocusPredictor(base_predictor, args.model_dir)
    base_predictor.session = CachedSession(base_predictor.session)
    head = serving_predictor
    while isinstance(head, FocusPredictor):
        head.focus_session = CachedSession(head.focus_session)
        if head.geometry_session is not None: head.geometry_session = CachedSession(head.geometry_session)
        head = head.base
    if not args.production_only:
        serving_predictor.focus_thresholds = {}
    session, labels = serving_predictor.focus_session, serving_predictor.focus_labels
    shape_session = ort.InferenceSession(str(args.shape_dir / 'focus_classifier.onnx'), sess_options=options) if args.shape_dir else None
    base_session, base_labels = base_predictor.session, base_predictor.labels
    if args.production_only and (args.shape_dir or args.y_scale != 1):
        raise ValueError('Production policy must use the serving predictor without experimental overrides')
    short_stride = args.short_stride if args.short_stride is not None else (None if args.base_only else serving_predictor.short_stride)
    clips = [json.loads(p.read_text()) for p in sorted(args.traces.glob('*.json'))]
    if args.manifest:
        expected = {clip['file'] for clip in json.loads(args.manifest.read_text())}
        clips = [clip for clip in clips if clip['file'] in expected]
        if {clip['file'] for clip in clips} != expected:
            raise ValueError('Manifest videos are missing extraction; do not report an incomplete cohort as complete')
    report = {'traces': str(args.traces), 'clips': len(clips), 'stride': args.stride, 'experimental_y_scale': args.y_scale,
              'base_only': args.base_only, 'motion_override': args.motion_threshold, 'short_stride': short_stride,
              'base_sha256': hashlib.sha256((ROOT / 'ml/asl/artifacts/sign_classifier.onnx').read_bytes()).hexdigest(),
              'focus_sha256': hashlib.sha256((args.model_dir / 'focus_classifier.onnx').read_bytes()).hexdigest(),
              'focus_thresholds': serving_predictor.focus_thresholds, 'recover_labels': sorted(serving_predictor.recover_labels),
              'geometry_sha256': serving_predictor.geometry_sha256, 'geometry_thresholds': serving_predictor.geometry_thresholds,
              'base_specialist_sha256': getattr(serving_predictor.base, 'focus_sha256', None),
              'base_geometry_sha256': getattr(serving_predictor.base, 'geometry_sha256', None),
              'geometry_other_veto': getattr(serving_predictor, 'geometry_other_veto', None),
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest() if args.manifest else None,
              'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'shape_model': str(args.shape_dir) if args.shape_dir else None,
              'policy': 'production FocusPredictor.predict_candidate' if args.production_only else 'experimental replay',
              'policy_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                  for name in ('services/ml/app/predictor.py', 'services/ml/app/segmenter.py', 'ml/feature_spec.json')}, 'experiments': []}
    for threshold in ([serving_predictor.focus_threshold] if args.production_only or args.base_only else (.4, .5, .6, .7, .8, .9)):
        serving_predictor.focus_threshold = threshold
        results = []
        for clip in clips:
            segmenter = SignSegmenter(); segmenter.stride = args.stride; events = []
            segmenter.short_stride = short_stride
            if args.motion_threshold is not None:
                segmenter.motion_threshold = args.motion_threshold
            candidates = 0
            for frame in clip['landmarks']:
                if frame.get('type') == 'reset': segmenter.reset(); continue
                window = segmenter.push(frame['lm'], frame['timestampMs'])
                if window is None: continue
                candidates += 1
                if not args.base_only and not args.shape_dir and args.y_scale == 1:
                    prediction = serving_predictor.predict_candidate(window)
                    if segmenter.accept(prediction.label, prediction.confidence, prediction.margin, window_frames=window['frames']):
                        events.append(prediction.label)
                    continue
                x = window['window'][None].astype(np.float32)
                focus_x = x.copy(); focus_x[:, :, 1::3] *= args.y_scale
                focus = prediction_from_logits(session.run(None, {'landmarks': focus_x})[0][0], labels)
                base = prediction_from_logits(base_session.run(None, {base_session.get_inputs()[0].name: x})[0][0], base_labels)
                allowed = set(spec()['segmentation']['short_window_labels'])
                base_eligible = base.confidence >= .4 and base.margin >= .2 and (window['frames'] >= 32 or base.label in allowed)
                prediction = focus if not args.base_only and not base_eligible and focus.label in allowed and focus.confidence >= threshold and focus.margin >= .2 else base
                if not args.base_only and shape_session and not base_eligible and prediction is base and (focus.label != 'other' or focus.confidence < .95):
                    shape = prediction_from_logits(shape_session.run(None, {'landmarks': focus_x})[0][0], labels)
                    if shape.label not in ('other', 'sandwich') and shape.confidence >= .9 and shape.margin >= .5:
                        prediction = shape
                if not args.base_only and prediction is base and window['frames'] < 32:
                    segmenter.accept(base.label, 0, 0, window_frames=window['frames'])
                    continue
                if segmenter.accept(prediction.label, prediction.confidence, prediction.margin, window_frames=window['frames']):
                    events.append(prediction.label)
            results.append({'file': clip['file'], 'signer': clip['signer'], 'label': clip['label'], 'unknown': clip.get('unknown', False), 'events': events,
                            'candidates': candidates, 'frames': len(clip['landmarks']),
                            'hand_frames': sum(bool(any(f.get('lm', [])[:126])) for f in clip['landmarks']),
                            'exact': events == [clip['label']],
                            'correct': clip['label'] in events, 'wrong': [event for event in events if event != clip['label']]})
        summary = summarize(results, threshold)
        report['experiments'].append({'summary': summary,
            'calibration_signers': summarize([c for c in results if c['signer'] in CALIBRATION_SIGNERS], threshold),
            'test_signers': summarize([c for c in results if c['signer'] not in CALIBRATION_SIGNERS], threshold),
            'clips': results}); print(json.dumps(summary), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__': main()
