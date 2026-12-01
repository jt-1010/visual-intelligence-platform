"""Replay a recorded landmark session through the model and say what it saw.

    SIGN_RECORD=~/sign-recordings uvicorn app.main:app --port 8000
    # ...sign the problem sign a few times, then close the browser tab...
    python scripts/replay.py ~/sign-recordings/session-*.npy

For each stretch of signing it prints the model's top three, read normally
and mirrored, at the 1s / 1.5s / 2s window lengths, plus how often each hand
was actually detected. That separates "the hand was never tracked" from
"left and right are swapped" from "the model just confuses these two signs".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.features import mirror_frame, normalize_frame, resample, spec  # noqa: E402
from app.predictor import OnnxPredictor  # noqa: E402
from app.segmenter import SignSegmenter  # noqa: E402

LENGTHS = (32, 48, 64)


def top3(probs: np.ndarray, labels: list[str]) -> str:
    idx = np.argsort(-probs)[:3]
    return "  ".join(f"{labels[i]} {probs[i]:.2f}" for i in idx)


def replay(path: Path, model: OnnxPredictor) -> None:
    raw = np.load(path)
    per_hand = spec()["hands"]["points_per_hand"] * spec()["dims"]
    left_seen = np.any(raw[:, :per_hand] != 0, axis=1)
    right_seen = np.any(raw[:, per_hand : 2 * per_hand] != 0, axis=1)
    print(f"\n{path.name}: {len(raw)} frames (~{len(raw) / spec()['fps_target']:.1f}s)")
    print(f"  hand detected: left slot {left_seen.mean():.0%}, right slot {right_seen.mean():.0%}, "
          f"neither {(~left_seen & ~right_seen).mean():.0%}")

    norm = np.stack([normalize_frame(f) for f in raw])
    flip = np.stack([normalize_frame(mirror_frame(f)) for f in raw])
    seg = SignSegmenter()
    stretch_start = None
    for t, frame in enumerate(raw):
        candidate = seg.push(frame.tolist())
        if candidate is None:
            if stretch_start is not None and seg.quiet_windows >= seg.rest_windows:
                stretch_start = None
            continue
        if stretch_start is None:
            stretch_start = t
            print(f"  -- motion from {t / spec()['fps_target']:.1f}s")
        if (t - stretch_start) % 16:
            continue  # every ~0.5s is enough to read
        hands = ("L" if left_seen[t] else "-") + ("R" if right_seen[t] else "-")
        print(f"   {t / spec()['fps_target']:5.1f}s hands {hands}")
        for n in LENGTHS:
            if t + 1 < n:
                continue
            p = model.probs(resample(norm[t + 1 - n : t + 1], spec()["frames"]))
            m = model.probs(resample(flip[t + 1 - n : t + 1], spec()["frames"]))
            print(f"     {n:2d}f  normal: {top3(p, model.labels):40s} mirrored: {top3(m, model.labels)}")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model = OnnxPredictor()
    for arg in sys.argv[1:]:
        replay(Path(arg).expanduser(), model)


if __name__ == "__main__":
    main()
