"""SignOrder ML service: sign recognition over WebSocket, plus recommendations."""

from __future__ import annotations

import os
import time
from collections import deque

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .features import both_hands_fraction, feature_length, merge_synonyms, mirror_frame, normalize_frame, spec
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

# How live frames are oriented relative to the training data.
#
# Live testing (2026-12-01) showed left and right swapped against the training
# videos for at least one signer: HAMBURGER, a two-handed sign, was only
# recognised with frames mirrored, while one-handed signs did not need it.
#   off, 0               frames as the camera sees them
#   always, 1            mirror every frame before anything else sees it
#   twohand, (unset)     (default) mirror only windows where both hands are tracked in
#                        at least half the frames. HAMBURGER (two hands) needed
#                        the flip; one-handed signs such as numbers keep the
#                        orientation they were recognised in before.
#   best                 read both ways per window and keep the more confident.
#                        Gives each window two chances, so more false readings;
#                        this mode read ONE as LUNCH.
_mirror_env = os.environ.get("SIGN_MIRROR", "twohand").strip().lower()
MIRROR_MODE = {"1": "always", "0": "off", "": "twohand"}.get(_mirror_env, _mirror_env)
if MIRROR_MODE not in ("always", "off", "twohand", "best"):
    raise SystemExit(f"SIGN_MIRROR must be always, off, twohand or best, not {_mirror_env!r}")
print(f"[sign] mirroring: {MIRROR_MODE}")
MIRROR = MIRROR_MODE in ("best", "twohand")
TWO_HAND_SHARE = 0.5

# SIGN_RECORD=<folder> saves every connection's raw landmark frames there as
# .npy when it closes, so a misread sign can be replayed offline with
# scripts/replay.py instead of guessed at. Coordinates only, never images.
RECORD_DIR = os.environ.get("SIGN_RECORD")
if RECORD_DIR:
    print(f"[sign] SIGN_RECORD - saving landmark sessions to {RECORD_DIR}")


def _save_recording(frames: list[np.ndarray]) -> None:
    if not RECORD_DIR or not frames:
        return
    from pathlib import Path

    folder = Path(RECORD_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"session-{time.strftime('%Y%m%d-%H%M%S')}.npy"
    np.save(path, np.stack(frames))
    print(f"[sign] saved {len(frames)} frames to {path}")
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
    mirrored: deque[np.ndarray] = deque(maxlen=64)
    recent_raw: deque[np.ndarray] = deque(maxlen=spec()["segmentation"]["window_frames"])
    recording: list[np.ndarray] = []
    n_hand_values = spec()["hands"]["count"] * spec()["hands"]["points_per_hand"] * spec()["dims"]

    try:
        while True:
            msg = await ws.receive_json()

            if msg.get("type") == "reset":
                segmenter.reset()
                history.clear()
                mirrored.clear()
                recent_raw.clear()
                if guesses:
                    guesses.reset()
                continue
            if msg.get("type") == "guess_reset":
                # The person answered or dismissed "did you sign", or moved on.
                # Re-arm the offers without touching the sign latch, so the sign
                # they are holding right now is not emitted a second time.
                if guesses:
                    guesses.reset()
                # A picked answer counts as said, so it is not sent again a moment later.
                if isinstance(msg.get("picked"), str):
                    segmenter.hold(msg["picked"])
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
            raw = np.asarray(frame, dtype=np.float32)
            if RECORD_DIR:
                recording.append(raw)  # as the camera saw it; replay tries both ways
            if MIRROR_MODE == "always":
                raw = mirror_frame(raw)
                frame = raw.tolist()
            history.append(normalize_frame(raw))
            if MIRROR:
                mirrored.append(normalize_frame(mirror_frame(raw)))
                recent_raw.append(raw)
            # Hand landmarks are all zero when MediaPipe finds no hand.
            hands_up = any(v != 0 for v in frame[:n_hand_values])
            candidate = segmenter.push(frame)

            accepted = False
            window_probs = None
            if candidate is not None:
                if hasattr(PREDICTOR, "probs"):
                    # Read the last 1, 1.5 and 2 seconds, not just the last 32
                    # frames. Training squeezed each WHOLE clip (typically 2-3s)
                    # into 32 frames; a single 1s window shows the model a slice
                    # of a sign at a speed it never trained on. Averaging over
                    # several lengths lets whichever matches the signer win.
                    window_probs = multi_length_probs(PREDICTOR.probs, history)
                    if MIRROR_MODE == "twohand":
                        if both_hands_fraction(recent_raw) >= TWO_HAND_SHARE:
                            window_probs = multi_length_probs(PREDICTOR.probs, mirrored)
                    elif MIRROR:
                        flipped = multi_length_probs(PREDICTOR.probs, mirrored)
                        if flipped.max() > window_probs.max():
                            window_probs = flipped
                    window_probs = merge_synonyms(window_probs, PREDICTOR.labels)
                    idx = int(window_probs.argmax())
                    prediction = (PREDICTOR.labels[idx], float(window_probs[idx]))
                else:
                    prediction = PREDICTOR.predict(candidate["window"])
                if prediction is not None:  # None: no trained model, stay silent rather than invent
                    label, confidence = prediction
                    accepted = segmenter.accept(label, confidence)
                    if debug and window_probs is not None:
                        await ws.send_json(
                            {
                                "type": "debug",
                                "probs": [round(float(p), 4) for p in window_probs],
                                "motion": round(candidate["motion"], 4),
                                "accepted": accepted,
                            }
                        )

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
    finally:
        _save_recording(recording)


class RecommendRequest(BaseModel):
    cart: list[str] = []
    limit: int = 2


@app.post("/recommend")
def recommend(req: RecommendRequest) -> dict:
    return {"recommendations": RECOMMENDER.recommend(req.cart, req.limit)}
