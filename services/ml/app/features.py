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


def normalize_frame(vec: np.ndarray) -> np.ndarray:
    """Centre on the shoulder midpoint, scale by shoulder width.

    Removes where the person is standing and how big they are from the signal,
    leaving the shape of the sign. Without this the model spends its capacity
    memorising camera placement.
    """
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
    t = window.shape[0]
    if t == target_frames:
        return window
    src = np.linspace(0.0, 1.0, t)
    dst = np.linspace(0.0, 1.0, target_frames)
    return np.stack([np.interp(dst, src, window[:, c]) for c in range(window.shape[1])], axis=1)


def mirror_frame(vec: np.ndarray) -> np.ndarray:
    """Left-right mirror of one RAW frame (before `normalize_frame`).

    Swaps the two hand slots, swaps each left/right pose pair, and flips x.
    Undetected points stay exactly zero, so a missing hand still looks
    missing after normalisation. Used to read a signer whose dominant hand,
    or whose camera's mirroring, is the opposite of most of the training data.
    """
    s = spec()
    per_hand = s["hands"]["points_per_hand"]
    n_hand = s["hands"]["count"] * per_hand
    dims = s["dims"]
    names = s["pose_index_names"]

    pts = vec.reshape(-1, dims).copy()
    hands = pts[:n_hand].copy()
    pts[:per_hand], pts[per_hand:n_hand] = hands[per_hand:n_hand], hands[:per_hand]

    pose = pts[n_hand:].copy()
    for i, name in enumerate(names):
        if name.startswith("left_"):
            j = names.index("right_" + name[len("left_"):])
            pose[i], pose[j] = pts[n_hand + j], pts[n_hand + i]
    pts[n_hand:] = pose

    detected = np.any(pts != 0, axis=1)
    pts[detected, 0] = 1.0 - pts[detected, 0]
    return pts.reshape(-1)


def both_hands_fraction(raw_frames) -> float:
    """Share of RAW frames in which both hands were detected (non-zero)."""
    s = spec()
    per_hand = s["hands"]["points_per_hand"] * s["dims"]
    frames = list(raw_frames)
    if not frames:
        return 0.0
    both = [np.any(f[:per_hand] != 0) and np.any(f[per_hand : 2 * per_hand] != 0) for f in frames]
    return float(np.mean(both))


#: Labels the model knows as separate classes that mean the same order item.
#: The vocabulary maps FRIES to both "frenchfries" and "fry", and SODA to both
#: "soda" and "pop", so the model splits its confidence between two labels and
#: often neither clears the threshold. Their probabilities are added together
#: under the first name.
SYNONYMS: dict[str, str] = {"fry": "frenchfries", "pop": "soda"}


def merge_synonyms(probs: np.ndarray, labels: list[str]) -> np.ndarray:
    """Move each synonym's probability onto its canonical label (same shape)."""
    out = probs.copy()
    index = {label: i for i, label in enumerate(labels)}
    for alias, canonical in SYNONYMS.items():
        if alias in index and canonical in index:
            out[index[canonical]] += out[index[alias]]
            out[index[alias]] = 0.0
    return out
