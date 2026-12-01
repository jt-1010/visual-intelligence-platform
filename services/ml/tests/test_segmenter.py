"""Tests for the sign segmenter.

These cover the two failure modes that make a working classifier look broken:
classifying still hands, and emitting the same sign repeatedly because it spans
many overlapping windows.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.features import feature_length, spec  # noqa: E402
from app.segmenter import SignSegmenter  # noqa: E402

N_HAND = spec()["hands"]["count"] * spec()["hands"]["points_per_hand"]
POSE_NAMES = spec()["pose_index_names"]


def make_frame(t: int, moving: bool) -> list[float]:
    """A synthetic frame with anatomically plausible shoulders and optional wrist motion."""
    pts = np.zeros((N_HAND + len(POSE_NAMES), 3), dtype=np.float32)

    pts[N_HAND + POSE_NAMES.index("left_shoulder")] = [0.40, 0.40, 0.0]
    pts[N_HAND + POSE_NAMES.index("right_shoulder")] = [0.60, 0.40, 0.0]
    pts[N_HAND + POSE_NAMES.index("nose")] = [0.50, 0.30, 0.0]

    if moving:
        y = 0.55 + 0.05 * math.sin(t * 2 * math.pi / 20.0)
        x = 0.45 + 0.05 * math.cos(t * 2 * math.pi / 20.0)
    else:
        x, y = 0.45, 0.70

    pts[N_HAND + POSE_NAMES.index("left_wrist")] = [x, y, 0.0]
    pts[N_HAND + POSE_NAMES.index("right_wrist")] = [1.0 - x, y, 0.0]
    return pts.reshape(-1).tolist()


def test_frame_length_matches_spec():
    assert len(make_frame(0, True)) == feature_length()


def test_still_hands_never_produce_a_candidate():
    """The motion gate must hold shut for a person just standing there."""
    seg = SignSegmenter()
    candidates = [seg.push(make_frame(t, moving=False)) for t in range(120)]
    assert all(c is None for c in candidates)


def test_moving_hands_produce_candidates():
    seg = SignSegmenter()
    got = [c for t in range(120) if (c := seg.push(make_frame(t, moving=True))) is not None]
    assert got, "moving wrists should open the motion gate"
    assert got[0]["window"].shape == (spec()["frames"], feature_length())
    assert got[0]["motion"] > spec()["segmentation"]["motion_gate_threshold"]


def test_a_held_sign_with_repeating_motion_is_emitted_once():
    """EAT taps the mouth for as long as it is held, so the wrists never rest.

    A timer used to release the latch every ~1.7s, and one EAT came out as
    "eat eat eat". However long the sign is held, it is one word.
    """
    seg = SignSegmenter()
    emitted = []
    for t in range(300):  # ten seconds of continuous signing
        if seg.push(make_frame(t, moving=True)) is not None:
            if seg.accept("EAT", 0.95):
                emitted.append(t)

    assert len(emitted) == 1, f"one held sign, emitted at frames {emitted}"


def test_same_sign_can_repeat_without_rest_once_the_hands_leave_it():
    """Signing X, moving out of it, then X again is two signs, even with no rest."""
    seg = SignSegmenter()
    emitted = []

    def feed(label: str, confidence: float, windows: int) -> None:
        for _ in range(windows):
            if seg.accept(label, confidence):
                emitted.append(label)

    feed("BURGER", 0.95, 6)
    feed("BURGER", 0.1, seg.stability_windows)  # unsure: hands between signs
    feed("BURGER", 0.95, 6)

    assert emitted == ["BURGER", "BURGER"]


def test_a_brief_dip_inside_a_held_sign_does_not_repeat_it():
    seg = SignSegmenter()
    emitted = []
    pattern = ["EAT"] * 6 + ["low"] * (seg.stability_windows - 1) + ["EAT"] * 6
    for item in pattern:
        conf = 0.1 if item == "low" else 0.95
        if seg.accept("EAT", conf):
            emitted.append(item)

    assert emitted == ["EAT"]


def test_a_different_sign_is_emitted_immediately():
    """Changing sign is a boundary in itself -- no pause should be required."""
    seg = SignSegmenter()
    emitted = []
    for t in range(120):
        if seg.push(make_frame(t, moving=True)) is not None:
            label = "BURGER" if t < 60 else "FRIES"
            if seg.accept(label, 0.95):
                emitted.append(label)

    assert emitted == ["BURGER", "FRIES"]


def test_low_confidence_is_rejected():
    """A confident reading still has to be repeated before it is believed.

    This used to assert that one confident call emits. It no longer does, and
    the change is the point: a single window is exactly what a hand travelling
    through a sign produces.
    """
    seg = SignSegmenter()
    threshold = spec()["segmentation"]["confidence_threshold"]

    for _ in range(seg.stability_windows + 2):
        assert not seg.accept("BURGER", threshold - 0.01), "unsure readings never emit"

    emitted = [seg.accept("BURGER", threshold + 0.01) for _ in range(seg.stability_windows)]
    assert emitted[-1] is True, "a reading held for stability_windows is believed"
    assert emitted[:-1] == [False] * (seg.stability_windows - 1), "and not before"


def test_a_sign_passed_through_on_the_way_in_is_not_emitted():
    """Signing FOUR read as "spicy four spicy" -- the hand on its way in and out.

    The flanking readings last a window or two; the sign itself is held. Only
    the held one may reach the person.
    """
    seg = SignSegmenter()
    emitted = []

    def feed(label: str, windows: int) -> None:
        for _ in range(windows):
            if seg.accept(label, 0.95):
                emitted.append(label)

    feed("SPICY", 2)   # travelling into the handshape
    feed("FOUR", 8)    # the sign, held
    feed("SPICY", 2)   # travelling back out

    assert emitted == ["FOUR"], f"got {emitted}"


def test_a_flicker_does_not_break_a_held_sign():
    """One stray window inside a held sign must not split it into two signs."""
    seg = SignSegmenter()
    emitted = []
    for label in ["FOUR"] * 5 + ["SPICY"] + ["FOUR"] * 5:
        if seg.accept(label, 0.95):
            emitted.append(label)

    assert emitted == ["FOUR"], f"got {emitted}"


def test_returning_to_rest_clears_the_debounce():
    """Signing X, resting, then signing X again must emit twice, not once."""
    seg = SignSegmenter()

    def run(moving: bool, frames: int) -> int:
        n = 0
        for t in range(frames):
            if seg.push(make_frame(t, moving=moving)) is not None:
                if seg.accept("MORE", 0.95):
                    n += 1
        return n

    first = run(True, 40)
    run(False, 40)          # hands drop to the lap: a phrase boundary
    second = run(True, 40)

    assert first >= 1
    assert second >= 1, "a rest between two identical signs must reset the debounce"


def test_one_unsure_window_neither_counts_nor_breaks_a_run():
    """Live landmarks are noisy; one dip must not throw away a sign in progress."""
    seg = SignSegmenter()
    for _ in range(seg.stability_windows - 1):
        assert not seg.accept("BURGER", 0.95)
    assert not seg.accept("BURGER", seg.confidence_threshold - 0.01)
    assert seg.accept("BURGER", 0.95)


def test_two_unsure_windows_in_a_row_break_the_run():
    seg = SignSegmenter()
    for _ in range(seg.stability_windows - 1):
        assert not seg.accept("BURGER", 0.95)
    for _ in range(seg.miss_tolerance + 1):
        assert not seg.accept("BURGER", seg.confidence_threshold - 0.01)
    for _ in range(seg.stability_windows - 1):
        assert not seg.accept("BURGER", 0.95)
    assert seg.accept("BURGER", 0.95)


def test_single_window_stability_setting():
    seg = SignSegmenter()
    seg.stability_windows = 1
    assert seg.accept("BURGER", 0.95)
    assert not seg.accept("BURGER", 0.95)


def test_reset_clears_all_state_and_allows_same_sign():
    seg = SignSegmenter()
    for t in range(40):
        if seg.push(make_frame(t, moving=True)) is not None:
            seg.accept("BURGER", 0.95)
    assert seg.last_label == "BURGER"
    seg.quiet_windows = 1

    seg.reset()

    assert not seg.buffer
    assert seg.frames_seen == 0
    assert seg.off_windows == 0
    assert seg.misses == 0
    assert seg.last_label is None
    assert seg.candidate is None
    assert seg.candidate_windows == 0
    assert seg.quiet_windows == 0
    for _ in range(seg.stability_windows - 1):
        assert not seg.accept("BURGER", 0.95)
    assert seg.accept("BURGER", 0.95)


def test_mirror_swaps_sides_and_keeps_missing_points_zero():
    from app.features import mirror_frame

    frame = np.asarray(make_frame(0, moving=True), dtype=np.float32)
    frame[:3] = [0.2, 0.5, -0.1]  # left hand wrist present; right hand absent
    m = mirror_frame(frame).reshape(-1, 3)
    per_hand = spec()["hands"]["points_per_hand"]

    assert np.allclose(m[per_hand], [0.8, 0.5, -0.1]), "left hand moves to the right slot, x flipped"
    assert not m[:per_hand].any(), "the absent hand stays all-zero"
    ls = N_HAND + POSE_NAMES.index("left_shoulder")
    rs = N_HAND + POSE_NAMES.index("right_shoulder")
    assert np.allclose(m[ls], [1 - 0.60, 0.40, 0.0]) and np.allclose(m[rs], [1 - 0.40, 0.40, 0.0])
    assert np.allclose(mirror_frame(mirror_frame(frame)), frame), "mirroring twice is a no-op"


def test_both_hands_fraction_counts_frames_with_two_hands():
    from app.features import both_hands_fraction

    per_hand = spec()["hands"]["points_per_hand"] * 3
    one = np.asarray(make_frame(0, moving=True), dtype=np.float32)
    one[:3] = [0.3, 0.5, 0.0]
    two = one.copy()
    two[per_hand : per_hand + 3] = [0.7, 0.5, 0.0]
    assert both_hands_fraction([one, one, two, two]) == 0.5
    assert both_hands_fraction([one]) == 0.0
    assert both_hands_fraction([]) == 0.0


def test_synonyms_share_their_probability():
    from app.features import merge_synonyms

    labels = ["fry", "frenchfries", "pop", "soda", "want"]
    probs = np.asarray([0.25, 0.25, 0.1, 0.1, 0.3])
    merged = merge_synonyms(probs, labels)
    assert merged.argmax() == 1, "FRIES split 0.25/0.25 beats WANT at 0.3 once combined"
    assert np.isclose(merged[1], 0.5) and merged[0] == 0 and np.isclose(merged[3], 0.2)
    assert np.isclose(merged.sum(), 1.0)
    assert np.allclose(merge_synonyms(probs, ["a", "b", "c", "d", "e"]), probs)
