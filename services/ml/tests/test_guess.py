"""When no sign is confident, offer the model's best guesses instead of nothing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.guess import GuessTracker, multi_length_probs  # noqa: E402

LABELS = ["cheese", "hamburger", "sandwich", "want"]


def p(*values: float) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def test_offers_top_three_averaged_over_the_attempt_when_hands_drop():
    g = GuessTracker(LABELS, min_windows=2, max_windows=50, rest_frames=3)
    assert g.update(True, p(0.4, 0.3, 0.2, 0.1)) is None
    assert g.update(True, p(0.2, 0.5, 0.2, 0.1)) is None
    assert g.update(False, None) is None
    assert g.update(False, None) is None
    offer = g.update(False, None)
    assert [o["label"] for o in offer] == ["hamburger", "cheese", "sandwich"]
    assert abs(offer[0]["prob"] - 0.4) < 1e-6


def test_offers_while_still_signing_after_enough_windows():
    g = GuessTracker(LABELS, min_windows=2, max_windows=3, rest_frames=3)
    assert g.update(True, p(0.1, 0.7, 0.1, 0.1)) is None
    assert g.update(True, p(0.1, 0.7, 0.1, 0.1)) is None
    assert g.update(True, p(0.1, 0.7, 0.1, 0.1))[0]["label"] == "hamburger"


def test_windows_with_hands_down_are_ignored():
    # Resting hands still jitter enough to be scored; those readings are not a sign.
    g = GuessTracker(LABELS, min_windows=1, max_windows=50, rest_frames=2)
    for _ in range(10):
        assert g.update(False, p(0.9, 0.05, 0.03, 0.02)) is None


def test_a_brief_flicker_of_hands_is_not_an_attempt():
    g = GuessTracker(LABELS, min_windows=3, max_windows=50, rest_frames=2)
    g.update(True, p(0.1, 0.7, 0.1, 0.1))
    assert g.update(False, None) is None
    assert g.update(False, None) is None
    # The short attempt was dropped, so a later one starts fresh.
    for _ in range(3):
        g.update(True, p(0.7, 0.1, 0.1, 0.1))
    g.update(False, None)
    assert g.update(False, None)[0]["label"] == "cheese"


def test_waits_for_an_answer_before_offering_again():
    g = GuessTracker(LABELS, min_windows=1, max_windows=1, rest_frames=1)
    assert g.update(True, p(0.1, 0.7, 0.1, 0.1)) is not None
    assert g.update(True, p(0.7, 0.1, 0.1, 0.1)) is None
    g.reset()
    assert g.update(True, p(0.7, 0.1, 0.1, 0.1))[0]["label"] == "cheese"


def test_multi_length_averages_only_the_lengths_available():
    seen = []

    def probs(window: np.ndarray) -> np.ndarray:
        seen.append(window.shape)
        return p(1, 0, 0, 0) if len(seen) == 1 else p(0, 1, 0, 0)

    history = [np.zeros(3) for _ in range(40)]
    out = multi_length_probs(probs, history, lengths=(32, 48, 64), frames=32)
    assert seen == [(32, 3)]
    assert out.tolist() == [1, 0, 0, 0]

    seen.clear()
    history = [np.zeros(3) for _ in range(64)]
    out = multi_length_probs(probs, history, lengths=(32, 48, 64), frames=32)
    assert seen == [(32, 3)] * 3
    assert np.allclose(out, [1 / 3, 2 / 3, 0, 0])
