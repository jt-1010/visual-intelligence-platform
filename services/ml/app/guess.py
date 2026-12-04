from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .features import resample


def multi_length_probs(
    probs: Callable[[np.ndarray], np.ndarray],
    history: Sequence[np.ndarray],
    lengths: tuple[int, ...] = (32, 48, 64),
    frames: int = 32,
) -> np.ndarray:
    """Average the model over the last 1, 1.5 and 2 seconds.

    Training squeezed whole clips into `frames`, so a person signing slower or
    faster than the dataset is read better by one of the longer windows.
    """
    window = np.stack(list(history))
    usable = [n for n in lengths if n <= len(window)]
    return np.mean([probs(resample(window[-n:], frames)) for n in usable], axis=0)


class GuessTracker:
    """Collect readings while the hands are up; offer the top `k` when the attempt ends.

    Live, the right sign is usually in the model's top few even when it never
    clears the threshold, so asking beats both silence and guessing.
    """

    def __init__(
        self,
        labels: list[str],
        k: int = 3,
        min_windows: int = 4,
        max_windows: int = 30,
        rest_frames: int = 10,
        min_top: float = 0.12,
    ) -> None:
        self.labels = labels
        self.k = k
        self.min_windows = min_windows
        # Asking mid-signing every ~2s (16 windows) read as nagging; ~4s while hands stay up.
        self.max_windows = max_windows
        self.rest_frames = rest_frames
        # Below this the best guess is noise (live: "pizza 0.09"); real attempts topped 0.14+.
        self.min_top = min_top
        self.reset()

    def reset(self) -> None:
        self.total: np.ndarray | None = None
        self.windows = 0
        self.rest = 0
        # One offer at a time: nothing new until the person answers (the client resets).
        self.waiting = False

    def update(self, hands_up: bool, probs: np.ndarray | None) -> list[dict] | None:
        if self.waiting:
            return None
        if hands_up:
            self.rest = 0
            if probs is not None:
                self.total = probs if self.total is None else self.total + probs
                self.windows += 1
                if self.windows >= self.max_windows:
                    return self._offer()
            return None

        self.rest += 1
        if self.rest < self.rest_frames:
            return None
        if self.windows >= self.min_windows:
            return self._offer()
        # Too short to be a sign: a hand passing through frame.
        self.total, self.windows = None, 0
        return None

    def _offer(self) -> list[dict] | None:
        mean = self.total / self.windows
        top = np.argsort(-mean)[: self.k]
        self.total, self.windows = None, 0
        if mean[top[0]] < self.min_top:
            return None
        self.waiting = True
        return [{"label": self.labels[i], "prob": round(float(mean[i]), 3)} for i in top]
