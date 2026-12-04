"""Optional whole-application classifier, isolated from validated production weights."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .features import feature_length, spec
from .predictor import Prediction, prediction_from_logits


class ApplicationPredictor:
    name = 'onnx+application'
    ready = True
    application_preserve_labels = ()
    _preserve_set = frozenset()
    _application_index = {}
    application_preserve_competing_threshold = .25
    application_preserve_competing_support = .04
    application_preserve_other_threshold = None

    def __init__(self, base, directory: Path):
        import onnxruntime as ort
        self.base = base
        manifest = json.loads((directory / 'application_manifest.json').read_text())
        self.application_labels = manifest['labels']
        labels = self.application_labels
        if (not isinstance(labels, list) or len(labels) < 2 or labels[0] != 'other'
                or any(not isinstance(w, str) or not w.strip() for w in labels) or len(set(labels)) != len(labels)):
            raise ValueError('Invalid application vocabulary')
        path = directory / 'application_classifier.onnx'
        self.application_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if manifest['model_sha256'] != self.application_sha256:
            raise ValueError('Application weights do not match metadata')
        self.application_threshold = manifest.get('threshold', .7)
        self.application_thresholds = manifest.get('thresholds', {})
        self.application_min_frames = manifest.get('minimum_frames', 8)
        self.application_min_frames_by_label = manifest.get('minimum_frames_by_label', {})
        def threshold(value):
            return type(value) in (int, float) and np.isfinite(value) and .4 <= value <= 1
        if not threshold(self.application_threshold) or (not isinstance(self.application_thresholds, dict)
                or not set(self.application_thresholds).issubset(labels[1:])
                or not all(threshold(v) for v in self.application_thresholds.values())):
            raise ValueError('Invalid application thresholds')
        def frame_count(value): return type(value) is int and 4 <= value <= 32
        if not frame_count(self.application_min_frames) or (not isinstance(self.application_min_frames_by_label, dict)
                or not set(self.application_min_frames_by_label).issubset(labels[1:])
                or not all(frame_count(v) for v in self.application_min_frames_by_label.values())):
            raise ValueError('Invalid application context lengths')
        preserve = manifest.get('preserve_labels', [])
        base_labels = set(getattr(base, 'labels', []))
        if (not isinstance(preserve, list) or any(not isinstance(w, str) for w in preserve)
                or len(set(preserve)) != len(preserve) or not set(preserve).issubset(set(labels[1:]) & base_labels)):
            raise ValueError('Invalid preserved specialist vocabulary')
        self.application_preserve_labels = sorted(preserve)
        self._preserve_set = frozenset(self.application_preserve_labels)
        self._application_index = {word: idx for idx, word in enumerate(labels)}
        def unit_bound(value):
            return type(value) in (int, float) and np.isfinite(value) and 0 <= value <= 1
        self.application_preserve_competing_threshold = manifest.get('preserve_competing_threshold', .25)
        self.application_preserve_competing_support = manifest.get('preserve_competing_support', .04)
        self.application_preserve_other_threshold = manifest.get('preserve_other_threshold')
        if (not unit_bound(self.application_preserve_competing_threshold)
                or not unit_bound(self.application_preserve_competing_support)
                or (self.application_preserve_other_threshold is not None and not threshold(self.application_preserve_other_threshold))):
            raise ValueError('Invalid specialist preservation policy')
        options = ort.SessionOptions(); options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        if (self.session.get_inputs()[0].shape[1:] != [32, feature_length()]
                or self.session.get_outputs()[0].shape[-1] != len(labels)):
            raise ValueError('Application model does not match serving geometry or vocabulary')
        self.input_name = self.session.get_inputs()[0].name
        self.model_sha256 = base.model_sha256
        self.labels = [*base.labels, *(w for w in labels[1:] if w not in base.labels)]
        self.short_stride = 2

    def configure_segmenter(self, segmenter):
        segmenter.short_stride = self.short_stride
        segmenter.short_window_labels.update(self.application_labels[1:])

    def raw_logits(self, window):
        if window.shape != (32, feature_length()) or not np.isfinite(window).all():
            raise ValueError('Invalid application window')
        return self.session.run(None, {self.input_name: window[None].astype(np.float32)})[0][0]

    @staticmethod
    def probabilities(logits):
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.sum(exp, axis=-1, keepdims=True)

    def raw_prediction(self, window):
        return prediction_from_logits(self.raw_logits(window), self.application_labels)

    def gate_candidate(self, result, frames, *, probs=None, candidate=None, base_prediction=None, preserve=True):
        minimum = self.application_min_frames_by_label.get(result.label, self.application_min_frames)
        cut = self.application_thresholds.get(result.label, self.application_threshold)
        if (result.label != 'other' and frames >= minimum
                and result.confidence >= cut and result.margin >= .2):
            return result
        if preserve and self._preserve_set:
            base = base_prediction
            if base is None and candidate is not None and hasattr(self, 'base'):
                base = (self.base.predict_candidate(candidate) if hasattr(self.base, 'predict_candidate')
                        else self.base.predict(candidate['window']))
            if base is not None and base.label in self._preserve_set and base.confidence >= .4 and base.margin >= .2:
                idx = self._application_index.get(base.label)
                base_support = (float(probs[idx]) if probs is not None and idx is not None
                                else (result.confidence if result.label == base.label else 0.0))
                other_prob = float(probs[0]) if probs is not None else (result.confidence if result.label == 'other' else 0.0)
                competing = (result.label != base.label
                             and (1.0 - other_prob) >= self.application_preserve_competing_threshold
                             and base_support < self.application_preserve_competing_support)
                background = (self.application_preserve_other_threshold is not None and result.label == 'other'
                              and other_prob >= self.application_preserve_other_threshold
                              and base_support < self.application_preserve_competing_support)
                if not competing and not background:
                    return base
        # Background and incomplete signs abstain. A closed-vocabulary model
        # must not put an unrelated word into an order when the new head rejects it.
        return Prediction(result.label, 0, result.runner_up, 0)

    def predict_candidate(self, candidate):
        if type(self).raw_prediction is ApplicationPredictor.raw_prediction and self._preserve_set:
            logits = self.raw_logits(candidate['window'])
            return self.gate_candidate(prediction_from_logits(logits, self.application_labels),
                                       candidate['frames'], probs=self.probabilities(logits), candidate=candidate)
        return self.gate_candidate(self.raw_prediction(candidate['window']), candidate['frames'], candidate=candidate)

    def predict(self, window):
        return self.predict_candidate({'window': window, 'frames': 32})

    def diagnose_candidate(self, candidate):
        heads = self.base.diagnose_candidate(candidate) if hasattr(self.base, 'diagnose_candidate') else {}
        if 'context' in heads: heads['primary'] = heads['context']
        result = self.raw_prediction(candidate['window'])
        heads['context'] = {'label': result.label, 'confidence': result.confidence,
                            'margin': result.margin, 'runnerUp': result.runner_up}
        return heads
