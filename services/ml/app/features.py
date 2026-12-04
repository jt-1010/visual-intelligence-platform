"""Landmark feature extraction, driven by the shared spec.

Both this module and the browser read ml/feature_spec.json. That file is the
contract: if training and inference ever disagree about which landmarks go
into the vector or how they are normalised, the model degrades quietly and the
cause is close to impossible to spot from the outside.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SPEC_PATH = Path(__file__).resolve().parents[3] / "ml" / "feature_spec.json"


@lru_cache(maxsize=1)
def spec() -> dict:
    with SPEC_PATH.open() as f:
        return json.load(f)


def feature_length() -> int:
    return int(spec()["feature_length"])


def frame_array(raw_frame) -> np.ndarray:
    """Validate the wire format before numeric coercion can hide bad values."""
    if not isinstance(raw_frame, (list, np.ndarray)) or len(raw_frame) != feature_length():
        raise ValueError(f"expected {feature_length()} finite numbers")
    if any(isinstance(v, (bool, str)) or not isinstance(v, (int, float, np.number)) for v in raw_frame):
        raise ValueError("landmarks must be numbers, not strings or booleans")
    with np.errstate(over="ignore", invalid="ignore"):
        vec = np.asarray(raw_frame, dtype=np.float32)
    if vec.shape != (feature_length(),) or not np.isfinite(vec).all():
        raise ValueError(f"expected {feature_length()} finite numbers")
    return vec


def shoulders_visible(vec: np.ndarray) -> bool:
    s = spec()
    offset = s["hands"]["count"] * s["hands"]["points_per_hand"]
    pose = vec.reshape(-1, s["dims"])[offset:]
    left = pose[s["pose_index_names"].index("left_shoulder")]
    right = pose[s["pose_index_names"].index("right_shoulder")]
    return bool(np.any(left) and np.any(right) and np.linalg.norm(left[:2] - right[:2]) >= 1e-3)


def normalize_frame(vec: np.ndarray) -> np.ndarray:
    """Centre on the shoulder midpoint, scale by shoulder width.

    Removes where the person is standing and how big they are from the signal,
    leaving the shape of the sign. Without this the model spends its capacity
    memorising camera placement.
    """
    vec = frame_array(vec)
    s = spec()
    n_hand = s["hands"]["count"] * s["hands"]["points_per_hand"]
    dims = s["dims"]
    pose_names = s["pose_index_names"]

    pts = vec.reshape(-1, dims).copy()
    pose = pts[n_hand:]

    li = pose_names.index("left_shoulder")
    ri = pose_names.index("right_shoulder")
    l_sh, r_sh = pose[li], pose[ri]

    mid = (l_sh + r_sh) / 2.0
    width = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
    if width < 1e-6:
        # No shoulders visible this frame; leave it alone rather than divide by
        # near-zero and emit garbage the model has never seen.
        return vec

    pts = (pts - mid) / width
    return pts.reshape(-1)


def resample(window: np.ndarray, target_frames: int) -> np.ndarray:
    """Linearly resample a (T, F) window to (target_frames, F).

    Signs are performed at different speeds by different people. Fixing the
    frame count makes duration a non-feature, which is what we want -- the same
    sign made slowly is still that sign.
    """
    if (not isinstance(target_frames, int) or isinstance(target_frames, bool)
            or target_frames < 1 or window.ndim != 2 or min(window.shape) < 1
            or not np.isfinite(window).all()):
        raise ValueError("resample requires a finite nonempty (time, features) array and positive target")
    t = window.shape[0]
    if t == target_frames:
        return window
    src = np.linspace(0.0, 1.0, t)
    dst = np.linspace(0.0, 1.0, target_frames)
    out = np.stack([np.interp(dst, src, window[:, c]) for c in range(window.shape[1])], axis=1)
    return out.astype(window.dtype if window.dtype.kind == "f" else np.float32)
