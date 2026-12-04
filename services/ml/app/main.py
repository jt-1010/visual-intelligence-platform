"""SignOrder ML service: sign recognition over WebSocket, plus recommendations."""

from __future__ import annotations

import time
import logging
import hashlib
import json
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .features import feature_length, spec
from .predictor import load_predictor
from .recommender import load_recommender
from .segmenter import SignSegmenter
from .speech import router as speech_router

app = FastAPI(title="SignOrder ML", version="0.1.0")
app.include_router(speech_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parents[3]
POLICY_SHA256 = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
    'services/ml/app/main.py', 'services/ml/app/predictor.py', 'services/ml/app/segmenter.py',
    'services/ml/app/features.py', 'services/ml/app/application_predictor.py', 'ml/feature_spec.json')}
PREDICTOR = load_predictor()
RECOMMENDER = load_recommender()


def model_identity() -> str:
    def configuration(predictor):
        settings = {name: getattr(predictor, name, None) for name in ('model_sha256', 'focus_sha256',
            'geometry_sha256', 'focus_threshold', 'focus_thresholds', 'geometry_thresholds',
            'geometry_other_veto', 'background_veto', 'number_consensus', 'extension_only', 'short_stride', 'focus_labels',
            'application_sha256', 'application_labels', 'application_threshold', 'application_thresholds',
            'application_min_frames', 'application_min_frames_by_label',
            'application_preserve_labels', 'application_preserve_competing_threshold',
            'application_preserve_competing_support', 'application_preserve_other_threshold')}
        settings['recover_labels'] = sorted(getattr(predictor, 'recover_labels', []))
        if getattr(getattr(predictor, 'base', None), 'focus_sha256', None):
            settings['base_specialist'] = configuration(predictor.base)
        return settings
    settings = configuration(PREDICTOR)
    settings['policy'] = POLICY_SHA256
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


@app.get("/health")
def health() -> dict:
    segmentation = dict(spec()['segmentation'])
    if getattr(PREDICTOR, 'short_stride', None) is not None:
        segmentation['short_stride_frames'] = PREDICTOR.short_stride
    if hasattr(PREDICTOR, 'configure_segmenter'):
        configured = SignSegmenter(); PREDICTOR.configure_segmenter(configured)
        segmentation['short_window_labels'] = sorted(configured.short_window_labels)
    return {
        "ok": True,
        "sign_model": PREDICTOR.name,
        "model_identity": model_identity(),
        "sign_ready": PREDICTOR.ready,
        "recommender": RECOMMENDER.name,
        "feature_length": feature_length(),
        "frames": spec()["frames"],
        "vocabulary": getattr(PREDICTOR, "labels", []),
        "segmentation": segmentation,
        "landmark_detection": spec()["landmark_detection"],
        "focus_model_sha256": getattr(PREDICTOR, 'focus_sha256', None),
        "model_sha256": getattr(PREDICTOR, 'model_sha256', None),
        "application_model_sha256": getattr(PREDICTOR, 'application_sha256', None),
        "application_confidence_threshold": getattr(PREDICTOR, 'application_threshold', None),
        "application_confidence_thresholds": getattr(PREDICTOR, 'application_thresholds', None),
        "application_minimum_frames": getattr(PREDICTOR, 'application_min_frames', None),
        "application_minimum_frames_by_label": getattr(PREDICTOR, 'application_min_frames_by_label', None),
        "application_preserve_labels": list(PREDICTOR.application_preserve_labels) if hasattr(PREDICTOR, 'application_sha256') else None,
        "application_preserve_competing_threshold": getattr(PREDICTOR, 'application_preserve_competing_threshold', None) if hasattr(PREDICTOR, 'application_sha256') else None,
        "application_preserve_competing_support": getattr(PREDICTOR, 'application_preserve_competing_support', None) if hasattr(PREDICTOR, 'application_sha256') else None,
        "application_preserve_other_threshold": getattr(PREDICTOR, 'application_preserve_other_threshold', None) if hasattr(PREDICTOR, 'application_sha256') else None,
        "focus_confidence_threshold": getattr(PREDICTOR, 'focus_threshold', None),
        "focus_confidence_thresholds": getattr(PREDICTOR, 'focus_thresholds', None),
        "focus_recovery_vocabulary": sorted(getattr(PREDICTOR, 'recover_labels', [])),
        "geometry_model_sha256": getattr(PREDICTOR, 'geometry_sha256', None),
        "geometry_thresholds": getattr(PREDICTOR, 'geometry_thresholds', None),
        "geometry_other_veto": getattr(PREDICTOR, 'geometry_other_veto', None),
        "background_veto": getattr(PREDICTOR, 'background_veto', False),
        "number_consensus": getattr(PREDICTOR, 'number_consensus', False),
        "base_specialist_sha256": getattr(getattr(PREDICTOR, 'base', None), 'focus_sha256', None),
        "base_geometry_sha256": getattr(getattr(PREDICTOR, 'base', None), 'geometry_sha256', None),
        "policy_sha256": POLICY_SHA256,
    }


@app.websocket("/ws/sign")
async def ws_sign(ws: WebSocket) -> None:
    """Landmark frames in, sign events out.

    Feedback is opt-in and limited to two updates/second. A rejected window
    never becomes a sign event or an ordering action.
    """
    await ws.accept()
    segmenter = SignSegmenter()
    segmenter.short_stride = getattr(PREDICTOR, 'short_stride', segmenter.short_stride)
    if hasattr(PREDICTOR, 'configure_segmenter'): PREDICTOR.configure_segmenter(segmenter)
    feedback_enabled = False
    diagnostics_enabled = False
    last_feedback = 0.0
    prediction_feedback: dict = {}

    async def send_feedback() -> None:
        nonlocal last_feedback
        now = time.perf_counter()
        if not feedback_enabled or now - last_feedback < 0.5:
            return
        last_feedback = now
        packet = segmenter.feedback()
        if packet["stage"] in ("uncertain", "stabilizing", "held", "recognized"):
            packet.update(prediction_feedback)
        await ws.send_json(packet)

    # Tell the client up front whether sign recognition can work at all, so the
    # UI can say "not trained yet" instead of implying it is listening.
    await ws.send_json(
        {"type": "status", "model": PREDICTOR.name, "ready": PREDICTOR.ready, "modelIdentity": model_identity(),
         "vocabulary": getattr(PREDICTOR, "labels", [])}
    )

    try:
        while True:
            try:
                msg = await ws.receive_json()
            except (ValueError, TypeError):
                segmenter.interrupt()
                await ws.send_json({"type": "error", "message": "expected a JSON object"})
                continue
            if not isinstance(msg, dict):
                segmenter.interrupt()
                await ws.send_json({"type": "error", "message": "expected a JSON object"})
                continue

            if msg.get("type") == "reset":
                segmenter.reset()
                prediction_feedback = {}
                continue
            if msg.get("type") == "configure":
                feedback_enabled = msg.get("feedback") is True
                diagnostics_enabled = msg.get("diagnostics") is True
                continue
            if msg.get("type") == "debug":
                diagnostics_enabled = msg.get("on") is True
                continue
            if msg.get("type") == "guess_reset":
                continue
            if msg.get("type") == "flush":
                request_id = msg.get('id')
                if not isinstance(request_id, str) or not 0 < len(request_id) <= 64:
                    await ws.send_json({'type': 'error', 'message': 'Invalid flush identifier'})
                    continue
                await ws.send_json({'type': 'flushed', 'id': request_id})
                continue

            started = time.perf_counter()
            try:
                timestamp = msg.get("timestampMs")
                if timestamp is not None and (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))):
                    raise ValueError("timestampMs must be a number")
                candidate = segmenter.push(msg.get("lm"), timestamp_ms=timestamp)
            except ValueError as exc:
                segmenter.interrupt()
                await ws.send_json({"type": "error", "message": str(exc)})
                continue
            if candidate is None:
                await send_feedback()
                continue

            try:
                classify = getattr(PREDICTOR, 'predict_candidate', None)
                prediction = classify(candidate) if classify else PREDICTOR.predict(candidate["window"])
            except (ValueError, RuntimeError):
                logging.exception("sign inference failed")
                segmenter.interrupt()
                await ws.send_json({"type": "error", "message": "sign recognition failed; please try again"})
                continue
            if prediction is None:
                continue  # no trained model: stay silent rather than invent

            prediction_feedback = {
                "label": prediction.label, "confidence": round(prediction.confidence, 3),
                "margin": round(prediction.margin, 3), "runnerUp": prediction.runner_up,
            }
            if diagnostics_enabled:
                diagnose = getattr(PREDICTOR, 'diagnose_candidate', None)
                await ws.send_json({'type': 'diagnostic', 'timestampMs': timestamp,
                    'windowFrames': candidate['frames'], 'prediction': prediction_feedback,
                    'heads': diagnose(candidate) if diagnose else {'original': prediction_feedback}})
            if not segmenter.accept(prediction.label, prediction.confidence, prediction.margin,
                                    window_frames=candidate["frames"]):
                await send_feedback()
                continue

            await ws.send_json(
                {
                    "type": "sign",
                    "label": prediction.label,
                    "confidence": round(prediction.confidence, 3),
                    "margin": round(prediction.margin, 3),
                    "runnerUp": prediction.runner_up,
                    "motion": round(candidate["motion"], 4),
                    "latencyMs": round((time.perf_counter() - started) * 1000, 2),
                    "model": PREDICTOR.name,
                }
            )
            await send_feedback()
    except WebSocketDisconnect:
        pass


class RecommendRequest(BaseModel):
    cart: list[str] = []
    limit: int = 2


@app.post("/recommend")
def recommend(req: RecommendRequest) -> dict:
    return {"recommendations": RECOMMENDER.recommend(req.cart, req.limit)}
