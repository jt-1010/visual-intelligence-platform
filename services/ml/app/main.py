"""SignOrder ML service: sign recognition over WebSocket, plus recommendations."""

from __future__ import annotations

import time
from collections import deque

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .features import feature_length, normalize_frame, spec
from .guess import GuessTracker, multi_length_probs
from .predictor import load_predictor
from .recommender import load_recommender
from .segmenter import SignSegmenter

app = FastAPI(title="SignOrder ML", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PREDICTOR = load_predictor()
RECOMMENDER = load_recommender()


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "sign_model": PREDICTOR.name,
        "sign_ready": PREDICTOR.ready,
        "recommender": RECOMMENDER.name,
        "feature_length": feature_length(),
        "frames": spec()["frames"],
    }


@app.websocket("/ws/sign")
async def ws_sign(ws: WebSocket) -> None:
    """Landmark frames in, sign events out.

    The browser sends one message per camera frame; we reply only when a sign
    actually fires. Staying quiet is the normal case - most frames are a person
    lowering their hands or thinking.
    """
    await ws.accept()
    segmenter = SignSegmenter()
    expected = feature_length()

    # Tell the client up front whether sign recognition can work at all, so the
    # UI can say "not trained yet" instead of implying it is listening.
    await ws.send_json(
        {
            "type": "status",
            "model": PREDICTOR.name,
            "ready": PREDICTOR.ready,
            "labels": getattr(PREDICTOR, "labels", []),
            "threshold": spec()["segmentation"]["confidence_threshold"],
        }
    )
    # Opt-in per connection: stream what the model thinks of every window,
    # so "it never sees my sign" can be checked instead of guessed.
    debug = False
    # Unsure readings become a "did you mean" offer instead of nothing.
    guesses = GuessTracker(PREDICTOR.labels) if hasattr(PREDICTOR, "probs") else None
    history: deque[np.ndarray] = deque(maxlen=64)
    n_hand_values = spec()["hands"]["count"] * spec()["hands"]["points_per_hand"] * spec()["dims"]

    try:
        while True:
            msg = await ws.receive_json()

            if msg.get("type") == "reset":
                segmenter.reset()
                history.clear()
                if guesses:
                    guesses.reset()
                continue
            if msg.get("type") == "debug":
                debug = bool(msg.get("on"))
                continue

            frame = msg.get("lm")
            if not isinstance(frame, list) or len(frame) != expected:
                await ws.send_json(
                    {
                        "type": "error",
                        "message": f"expected {expected} floats, got "
                        f"{len(frame) if isinstance(frame, list) else type(frame).__name__}",
                    }
                )
                continue

            started = time.perf_counter()
            history.append(normalize_frame(np.asarray(frame, dtype=np.float32)))
            # Hand landmarks are all zero when MediaPipe finds no hand.
            hands_up = any(v != 0 for v in frame[:n_hand_values])
            candidate = segmenter.push(frame)

            accepted = False
            window_probs = None
            if candidate is not None:
                prediction = PREDICTOR.predict(candidate["window"])
                if prediction is not None:  # None: no trained model, stay silent rather than invent
                    label, confidence = prediction
                    accepted = segmenter.accept(label, confidence)
                    if debug and hasattr(PREDICTOR, "probs"):
                        await ws.send_json(
                            {
                                "type": "debug",
                                "probs": [round(float(p), 4) for p in PREDICTOR.probs(candidate["window"])],
                                "motion": round(candidate["motion"], 4),
                                "accepted": accepted,
                            }
                        )
                    if guesses and not accepted:
                        window_probs = multi_length_probs(PREDICTOR.probs, history)

            if guesses and not accepted:
                offer = guesses.update(hands_up, window_probs)
                if offer:
                    await ws.send_json({"type": "guess", "options": offer})
            if not accepted:
                continue
            if guesses:
                guesses.reset()

            await ws.send_json(
                {
                    "type": "sign",
                    "label": label,
                    "confidence": round(confidence, 3),
                    "motion": round(candidate["motion"], 4),
                    "latencyMs": round((time.perf_counter() - started) * 1000, 2),
                    "model": PREDICTOR.name,
                }
            )
    except WebSocketDisconnect:
        pass


class RecommendRequest(BaseModel):
    cart: list[str] = []
    limit: int = 2


@app.post("/recommend")
def recommend(req: RecommendRequest) -> dict:
    return {"recommendations": RECOMMENDER.recommend(req.cart, req.limit)}
