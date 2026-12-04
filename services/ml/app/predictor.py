"""Sign classification.

Two implementations behind one interface. `OnnxPredictor` is the real trained
model from ml/asl. `StubPredictor` stands in until that model exists.

The stub is not throwaway scaffolding - it is how M0 gets built. Wiring the
browser, the segmenter, the agent and speech together while the classifier is
a known quantity means that when the real model lands, any breakage is
unambiguously the model's. Debugging a novel pipeline and a novel model at the
same time is how weeks disappear.
"""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .features import feature_length, spec

# SIGN_ARTIFACT_DIR lets an experiment (e.g. ml/asl_mamba/serve) be served
# without overwriting the committed model. Unset, behaviour is unchanged.
ARTIFACT_DIR = Path(
    os.environ.get("SIGN_ARTIFACT_DIR")
    or Path(__file__).resolve().parents[3] / "ml" / "asl" / "artifacts"
)
MODEL_PATH = ARTIFACT_DIR / "sign_classifier.onnx"
LABELS_PATH = ARTIFACT_DIR / "labels.json"


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    runner_up: str
    margin: float


def prediction_from_logits(logits: np.ndarray, labels: list[str]) -> Prediction:
    z = np.asarray(logits, dtype=np.float64)
    if z.shape != (len(labels),) or len(labels) < 2 or not np.isfinite(z).all():
        raise ValueError("model returned invalid logits or a mismatched vocabulary")
    e = np.exp(z - z.max())
    probs = e / e.sum()
    first, second = np.argsort(-z, kind="stable")[:2]
    return Prediction(labels[int(first)], float(probs[first]), labels[int(second)], float(probs[first] - probs[second]))


class Predictor(Protocol):
    name: str
    #: False means this predictor cannot actually recognise signs.
    ready: bool

    def predict(self, window: np.ndarray) -> Prediction | None: ...


class NullPredictor:
    """Recognises nothing, because we have not trained anything yet.

    This is the default until ml/asl exports a model, and it is deliberately
    silent rather than fake. An earlier version cycled a demo vocabulary so the
    pipeline could be exercised end to end -- and the result was a screen that
    appeared to read signs from a person who had not signed anything. Fabricated
    input is worse than no input: it puts words in the mouth of the exact user
    this system exists to serve, and it can add items to a real order.

    Set SIGN_STUB=1 to re-enable the fake emitter for pipeline debugging only.
    """

    name = "none"
    ready = False

    def predict(self, window: np.ndarray) -> Prediction | None:
        return None


class StubPredictor:
    """Cycles a demo vocabulary. Debugging only -- never on by default."""

    name = "stub"
    ready = False

    DEMO_SEQUENCE = ["WANT", "BURGER", "TWO", "FRIES", "DRINK", "FINISH"]

    def __init__(self) -> None:
        self._i = 0

    def predict(self, window: np.ndarray) -> Prediction:
        label = self.DEMO_SEQUENCE[self._i % len(self.DEMO_SEQUENCE)]
        self._i += 1
        return Prediction(label, 0.95, "debug-only", 0.9)


class OnnxPredictor:
    """The trained landmark Transformer, exported to ONNX."""

    name = "onnx"
    ready = True

    def __init__(self) -> None:
        import onnxruntime as ort  # imported lazily: optional dependency

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"])
        self.model_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        self.input_name = self.session.get_inputs()[0].name
        with LABELS_PATH.open() as f:
            self.labels: list[str] = json.load(f)
        if (not isinstance(self.labels, list) or len(self.labels) < 2
                or any(not isinstance(label, str) or not label.strip() for label in self.labels)
                or len(set(self.labels)) != len(self.labels)):
            raise ValueError("labels must be unique nonempty strings")
        expected = [spec()["frames"], feature_length()]
        if self.session.get_inputs()[0].shape[1:] != expected:
            raise ValueError("model input does not match feature_spec.json")
        if self.session.get_outputs()[0].shape[-1] != len(self.labels):
            raise ValueError("model output does not match labels.json")

    def predict(self, window: np.ndarray) -> Prediction:
        if window.shape != (spec()["frames"], feature_length()) or not np.isfinite(window).all():
            raise ValueError("invalid model window")
        batch = window[None, :, :].astype(np.float32)
        logits = self.session.run(None, {self.input_name: batch})[0][0]

        return prediction_from_logits(logits, self.labels)


class FocusPredictor:
    """Combine general vocabulary with calibrated number/food specialists."""

    name = 'onnx+focus'
    ready = True

    def __init__(self, base: OnnxPredictor, directory: Path, *, _depth: int = 0):
        import onnxruntime as ort
        metadata_path = directory / 'manifest.json'
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        if type(metadata.get('base_specialist', False)) is not bool:
            raise ValueError('Invalid base specialist setting')
        if metadata.get('base_specialist'):
            if _depth: raise ValueError('Only one preserved specialist is supported')
            base = FocusPredictor(base, directory / 'legacy', _depth=1)
        self.base = base
        self.focus_labels = json.loads((directory / 'focus_labels.json').read_text())
        canonical = set(spec()['segmentation']['short_window_labels'])
        if (not isinstance(self.focus_labels, list) or len(self.focus_labels) < 2
                or any(not isinstance(label, str) or not label for label in self.focus_labels)
                or len(set(self.focus_labels)) != len(self.focus_labels)
                or self.focus_labels[0] != 'other' or not set(self.focus_labels[1:]).issubset(set(base.labels) | canonical)):
            raise ValueError('Specialist vocabulary does not match ordering model')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.focus_session = ort.InferenceSession(str(directory / 'focus_classifier.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        if self.focus_session.get_inputs()[0].shape[1:] != [32, feature_length()]:
            raise ValueError('Specialist geometry does not match the serving contract')
        if self.focus_session.get_outputs()[0].shape[-1] != len(self.focus_labels):
            raise ValueError('Specialist output does not match its vocabulary')
        self.model_sha256 = base.model_sha256
        self.focus_sha256 = hashlib.sha256((directory / 'focus_classifier.onnx').read_bytes()).hexdigest()
        self.background_veto = metadata.get('background_veto', False)
        self.number_consensus = metadata.get('number_consensus', False)
        self.extension_only = metadata.get('extension_only', False)
        if type(self.background_veto) is not bool:
            raise ValueError('Invalid background rejection setting')
        if type(self.number_consensus) is not bool:
            raise ValueError('Invalid number consensus setting')
        if type(self.extension_only) is not bool or (self.extension_only and not self.number_consensus):
            raise ValueError('Number extension requires number consensus')
        if metadata.get('model_sha256', self.focus_sha256) != self.focus_sha256:
            raise ValueError('Specialist metadata does not match its model weights')
        if metadata.get('labels', self.focus_labels) != self.focus_labels:
            raise ValueError('Specialist metadata does not match its vocabulary')
        self.focus_threshold = metadata.get('focus_threshold', .7)
        def valid_threshold(value):
            return not isinstance(value, bool) and isinstance(value, (int, float)) and np.isfinite(value) and .4 <= value <= 1
        if not valid_threshold(self.focus_threshold):
            raise ValueError('Invalid specialist confidence threshold')
        recovered = metadata.get('recover_labels', [label for label in self.focus_labels if label in canonical])
        if (not isinstance(recovered, list) or any(not isinstance(label, str) for label in recovered)
                or len(set(recovered)) != len(recovered) or not set(recovered).issubset(canonical & set(self.focus_labels))):
            raise ValueError('Invalid specialist recovery vocabulary')
        self.recover_labels = set(recovered)
        self.focus_thresholds = metadata.get('focus_thresholds', {})
        if (not isinstance(self.focus_thresholds, dict) or not set(self.focus_thresholds).issubset(self.recover_labels)
                or not all(valid_threshold(value) for value in self.focus_thresholds.values())):
            raise ValueError('Invalid per-sign confidence thresholds')
        self.short_stride = metadata.get('short_stride_frames')
        if self.short_stride is not None and (type(self.short_stride) is not int or not 1 <= self.short_stride <= spec()['segmentation']['stride_frames']):
            raise ValueError('Invalid specialist sampling interval')
        self.geometry_session = None
        self.geometry_sha256 = None
        self.geometry_thresholds = {}
        geometry = metadata.get('geometry')
        if geometry is not None:
            self.geometry_thresholds = geometry['thresholds']
            if (not isinstance(self.geometry_thresholds, dict) or not set(self.geometry_thresholds).issubset(canonical & set(self.focus_labels))
                    or not self.geometry_thresholds or not all(valid_threshold(value) for value in self.geometry_thresholds.values())):
                raise ValueError('Invalid geometric recovery thresholds')
            self.geometry_other_veto = geometry.get('other_veto', .95)
            if not valid_threshold(self.geometry_other_veto):
                raise ValueError('Invalid geometric rejection threshold')
            path = directory / 'geometry_classifier.onnx'
            self.geometry_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if geometry.get('model_sha256') != self.geometry_sha256 or geometry.get('labels') != self.focus_labels:
                raise ValueError('Geometric digit weights or vocabulary do not match metadata')
            self.geometry_session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
            if (self.geometry_session.get_inputs()[0].shape[1:] != [32, feature_length()]
                    or self.geometry_session.get_outputs()[0].shape[-1] != len(self.focus_labels)):
                raise ValueError('Geometric digit model does not match the serving contract')
        if self.background_veto and self.geometry_session is None:
            raise ValueError('Background rejection requires the hand-geometry model')
        if self.number_consensus and self.geometry_session is None:
            raise ValueError('Number consensus requires the hand-geometry model')
        self.labels = [*base.labels, *(label for label in self.focus_labels if label not in base.labels
            and (label in self.recover_labels or label in self.geometry_thresholds))]

    def predict_candidate(self, candidate: dict) -> Prediction:
        return self.predict(candidate['window'], window_frames=candidate['frames'])

    def diagnose_candidate(self, candidate: dict) -> dict:
        """Explicit lab-only observations; these never change the serving decision."""
        window = candidate['window']
        original = self.base
        while isinstance(original, FocusPredictor): original = original.base
        heads = {'original': original.predict(window)}
        if isinstance(self.base, FocusPredictor): heads['primary'] = self.base.predict_candidate(candidate)
        for name, session in (('context', self.focus_session), ('handshape', self.geometry_session)):
            if session is not None:
                logits = session.run(None, {session.get_inputs()[0].name: window[None].astype(np.float32)})[0][0]
                heads[name] = prediction_from_logits(logits, self.focus_labels)
        return {name: {'label': answer.label, 'confidence': answer.confidence, 'margin': answer.margin,
            'runnerUp': answer.runner_up} for name, answer in heads.items()}

    def predict(self, window: np.ndarray, *, window_frames: int = 32) -> Prediction:
        base = (self.base.predict_candidate({'window': window, 'frames': window_frames})
            if hasattr(self.base, 'predict_candidate') else self.base.predict(window))
        allowed = set(spec()['segmentation']['short_window_labels'])
        number_consensus = getattr(self, 'number_consensus', False)
        base_eligible = (window_frames >= 32 or base.label in allowed) and base.confidence >= .4 and base.margin >= .2
        if base_eligible and not number_consensus and (not self.background_veto or base.label not in allowed):
            return base
        logits = self.focus_session.run(None, {self.focus_session.get_inputs()[0].name: window[None].astype(np.float32)})[0][0]
        focus = prediction_from_logits(logits, self.focus_labels)
        geometric = None
        threshold = self.focus_thresholds.get(focus.label, self.focus_threshold)
        if self.background_veto or number_consensus:
            logits = self.geometry_session.run(None, {self.geometry_session.get_inputs()[0].name: window[None].astype(np.float32)})[0][0]
            geometric = prediction_from_logits(logits, self.focus_labels)
            # A weak closed-vocabulary guess cannot overrule two trained number heads.
            if (number_consensus and focus.label != 'sandwich' and focus.label in allowed and focus.label in self.geometry_thresholds
                    and focus.label == geometric.label and focus.confidence >= threshold and focus.margin >= .2
                    and geometric.confidence >= self.geometry_thresholds[focus.label] and geometric.margin >= .2):
                return focus
            if getattr(self, 'extension_only', False):
                if (focus.label in self.recover_labels and focus.confidence >= threshold and focus.margin >= .2
                        and not (geometric.label == 'other' and geometric.confidence >= self.geometry_other_veto)):
                    return focus
                if (geometric.label in self.recover_labels and geometric.label in self.geometry_thresholds
                        and geometric.confidence >= self.geometry_thresholds[geometric.label] and geometric.margin >= .2
                        and focus.confidence < threshold):
                    return geometric
                # Do not let an uncertain new-number onset become an old-number word.
                if focus.label in self.recover_labels and focus.confidence >= .4 and focus.margin >= .2:
                    return Prediction(base.label, 0, focus.label, 0)
                if (base.label in self.geometry_thresholds and focus.label in self.geometry_thresholds
                        and focus.label != base.label and focus.confidence >= threshold and focus.margin >= .2):
                    return Prediction(base.label, 0, focus.label, 0)
                return base
            if base_eligible and base.label not in allowed:
                return base
            geometry_background = geometric.label == 'other' and geometric.confidence >= .4 and geometric.margin >= .2
            if base_eligible:
                # A closed-vocabulary guess cannot override two background rejections.
                if not (geometry_background and focus.label == 'other' and focus.confidence >= .4 and focus.margin >= .2):
                    return base
                return Prediction(base.label, 0, 'other', 0)
            if geometry_background:
                return Prediction(base.label, 0, 'other', 0)
        if focus.label in self.recover_labels and focus.confidence >= threshold and focus.margin >= .2:
            return focus
        if self.geometry_session is not None and not (focus.label == 'other' and focus.confidence >= self.geometry_other_veto):
            if geometric is None:
                logits = self.geometry_session.run(None, {self.geometry_session.get_inputs()[0].name: window[None].astype(np.float32)})[0][0]
                geometric = prediction_from_logits(logits, self.focus_labels)
            if geometric.label in self.geometry_thresholds and geometric.confidence >= self.geometry_thresholds[geometric.label] and geometric.margin >= .2:
                return geometric
        if window_frames < 32:
            return Prediction(base.label, 0, focus.label, 0)
        return base


def load_predictor() -> Predictor:
    if MODEL_PATH.exists() and LABELS_PATH.exists():
        try:
            predictor = OnnxPredictor()
            explicit_focus = os.environ.get('SIGN_FOCUS_ARTIFACT_DIR')
            focus_directory = Path(explicit_focus) if explicit_focus else ARTIFACT_DIR / 'focus'
            if explicit_focus or (focus_directory / 'focus_classifier.onnx').is_file():
                predictor = FocusPredictor(predictor, focus_directory)
            explicit_application = os.environ.get('SIGN_APPLICATION_ARTIFACT_DIR')
            application_directory = Path(explicit_application) if explicit_application else ARTIFACT_DIR / 'application'
            if explicit_application or (application_directory / 'application_classifier.onnx').is_file():
                from .application_predictor import ApplicationPredictor
                predictor = ApplicationPredictor(predictor, application_directory)
            print(f"[sign] loaded trained model: {MODEL_PATH.name} ({predictor.name})")
            return predictor
        except Exception as exc:  # noqa: BLE001
            # Never fall back silently. A stub quietly standing in for a model
            # you believe is loaded is a genuinely dangerous failure mode.
            print(f"[sign] FAILED to load {MODEL_PATH}: {exc}")

    if os.environ.get("SIGN_STUB") == "1":
        print("[sign] SIGN_STUB=1 - emitting FAKE signs. Debugging only.")
        return StubPredictor()

    print(f"[sign] no trained model at {MODEL_PATH}. Sign input is INACTIVE.")
    print("[sign] train one with ml/asl, or set SIGN_STUB=1 to fake it.")
    return NullPredictor()
