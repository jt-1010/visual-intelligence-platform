"""Turning a continuous landmark stream into discrete sign events.

This is the hard part, and it is worth being explicit about why.

The classifier answers "which sign is this 32-frame clip?". A person signing
at a kiosk does not produce clips - they produce an unbroken stream with no
markers for where one sign ends and the next begins. Everything below exists
to find those boundaries:

  motion gate   Hands resting in the lap still produce landmarks, and a
                classifier handed still hands will confidently return
                whichever sign happens to look most like stillness. We only
                classify when a tracked wrist or handshape is moving.

  sliding window  We re-classify every `stride` frames rather than waiting for
                a clip to end, so the first prediction lands mid-sign instead
                of after it.

  debounce      One sign spans many overlapping windows, so a naive loop emits
                the same sign five times in a row. Debouncing is the
                difference between "MORE" and "MORE MORE MORE MORE".
"""

from __future__ import annotations

from collections import deque
import math

import numpy as np

from .features import frame_array, normalize_frame, resample, shoulders_visible, spec


class SignSegmenter:
    def __init__(self) -> None:
        s = spec()["segmentation"]
        self.window_frames: int = s["window_frames"]
        self.min_window_frames: int = s.get("min_window_frames", self.window_frames)
        self.short_window_labels: set[str] = set(s.get("short_window_labels", []))
        self.stride: int = s["stride_frames"]
        self.short_stride: int | None = s.get('short_stride_frames')
        self.motion_threshold: float = s["motion_gate_threshold"]
        self.confidence_threshold: float = s["confidence_threshold"]
        self.margin_threshold: float = s.get("margin_threshold", 0.0)
        self.noise_windows: int = s.get("noise_tolerance_windows", 1)
        self.max_frame_gap_ms: float = s.get("max_frame_gap_ms", 250)
        self.hand_dropout_tolerance: int = s.get("hand_dropout_tolerance_frames", 2)
        self.debounce_frames: int = s["debounce_frames"]
        # How many consecutive quiet windows count as a real phrase boundary.
        #
        # Kept small on purpose. `_wrist_motion` is already a mean over the
        # whole 32-frame buffer, so a brief hold partway through a sign barely
        # moves it; this is a little hysteresis on top of that, not the main
        # defence. Raising it delays the boundary by roughly stride/fps seconds
        # per step, which pushes back how soon a repeated sign can be signed.
        # Read with a default so an older feature_spec.json still loads.
        self.rest_windows: int = s.get("rest_windows_for_boundary", 2)
        self.boundary_required_transitions = {label: set(values)
            for label, values in s.get('boundary_required_transitions', {}).items()}

        # How many windows in a row must agree before a sign is believed.
        #
        # The window is 32 frames wide and slides every `stride`, so while a
        # hand travels INTO a sign the window is full of a handshape that is
        # neither the sign before nor the sign after -- and the classifier, which
        # must answer something, names whatever that transition most resembles.
        # Signing FOUR produced "spicy four spicy": the real sign in the middle,
        # flanked by two readings of the hand on its way in and out.
        #
        # A transition is brief and a held sign is not, so agreement over time
        # separates them. This costs stride * windows frames of latency before a
        # sign appears (~0.4s at the defaults), which is the honest price of not
        # emitting words the person never signed.
        self.stability_windows: int = s.get("stability_windows", 3)

        self.target_frames: int = spec()["frames"]
        self.pose_names: list[str] = spec()["pose_index_names"]
        self.n_hand: int = spec()["hands"]["count"] * spec()["hands"]["points_per_hand"]
        self.dims: int = spec()["dims"]

        self.buffer: deque[np.ndarray] = deque(maxlen=self.window_frames)
        self.hand_presence: deque[np.ndarray] = deque(maxlen=self.window_frames)
        self.frames_seen = 0
        self.frames_since_window = 0
        self.full_window_seen = False
        self.frames_since_emit = 10**9
        self.last_label: str | None = None
        self.quiet_windows = 0
        self.quiet_frames = 0
        self.candidate: str | None = None
        self.candidate_windows = 0
        self.evidence: deque[str | None] = deque()
        self.last_timestamp_ms: float | None = None
        self.missing_hand_frames = 0
        self.stage = "no-hands"
        self.motion = 0.0
        self.frame_interval_ms: float | None = None
        self.timestamps: deque[float] = deque(maxlen=self.window_frames)

    def interrupt(self) -> None:
        """Discard noncontiguous evidence without re-emitting a held sign."""
        self.buffer.clear()
        self.hand_presence.clear()
        self.evidence.clear()
        self.candidate = None
        self.candidate_windows = 0
        self.quiet_windows = 0
        self.quiet_frames = 0
        self.timestamps.clear()
        self.motion = 0.0
        self.frames_since_window = 0
        self.full_window_seen = False

    def feedback(self) -> dict:
        duration = self.timestamps[-1] - self.timestamps[0] if len(self.timestamps) > 1 else 0
        return {
            "type": "feedback", "stage": self.stage,
            "bufferedFrames": len(self.buffer), "windowFrames": self.window_frames,
            "motion": round(self.motion, 4), "agreeingWindows": self.candidate_windows,
            "requiredWindows": self.stability_windows,
            "frameIntervalMs": self.frame_interval_ms,
            "captureFps": round((len(self.timestamps) - 1) * 1000 / duration, 1) if duration else None,
        }

    def _wrist_motion(self) -> float:
        """Mean frame-to-frame wrist displacement, in shoulder-width units.

        Wrists rather than fingers: finger landmarks jitter constantly from
        tracking noise even when the hand is still, so they would keep the gate
        permanently open.
        """
        if len(self.buffer) < 2:
            return 0.0

        lw = self.pose_names.index("left_wrist")
        rw = self.pose_names.index("right_wrist")
        idx = [self.n_hand + lw, self.n_hand + rw]

        pts = np.stack([f.reshape(-1, self.dims)[idx] for f in self.buffer])
        deltas = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
        return float(deltas.mean())

    def _hand_motion(self) -> float:
        """Track either hand independently, including articulation about its wrist."""
        hands = np.stack(self.buffer)[:, :self.n_hand * self.dims].reshape(-1, 2, 21, self.dims)[..., :2]
        visible = np.stack(self.hand_presence)
        valid_pairs = visible[1:] & visible[:-1]
        wrists = hands[:, :, 0]
        wrist_delta = np.linalg.norm(np.diff(wrists, axis=0), axis=-1)
        shape = hands[:, :, 1:] - wrists[:, :, None]
        shape_delta = np.linalg.norm(np.diff(shape, axis=0), axis=-1).mean(axis=-1)
        motion = 0.0
        for hand in range(2):
            mask = valid_pairs[:, hand]
            if mask.any():
                motion = max(motion, float(wrist_delta[mask, hand].mean()), float(shape_delta[mask, hand].mean()))
        return motion

    def push(self, raw_frame: list[float], timestamp_ms: float | None = None) -> dict | None:
        """Feed one frame. Returns a sign event, or None."""
        try:
            raw = frame_array(raw_frame)
        except ValueError:
            self.interrupt()
            raise
        if timestamp_ms is not None:
            if not math.isfinite(timestamp_ms) or timestamp_ms < 0:
                self.interrupt()
                raise ValueError("timestampMs must be finite and nonnegative")
            if self.last_timestamp_ms is not None:
                if timestamp_ms <= self.last_timestamp_ms:
                    return None
                self.frame_interval_ms = round(timestamp_ms - self.last_timestamp_ms, 1)
                if timestamp_ms - self.last_timestamp_ms > self.max_frame_gap_ms:
                    self.interrupt()
            self.last_timestamp_ms = timestamp_ms
        if not shoulders_visible(raw):
            self.interrupt()
            self.stage = "no-body"
            return None
        if not np.any(raw[:self.n_hand * self.dims]):
            self.missing_hand_frames += 1
            if self.buffer and self.missing_hand_frames <= self.hand_dropout_tolerance:
                # A short tracker occlusion is a held frame, as in training augmentation.
                # Never infer from the missing frame itself or bridge a longer absence.
                self.buffer.append(self.buffer[-1])
                self.hand_presence.append(self.hand_presence[-1])
                if timestamp_ms is not None:
                    self.timestamps.append(timestamp_ms)
                self.frames_seen += 1
                self.frames_since_window += 1
                self.frames_since_emit += 1
                self.stage = "no-hands"
                return None
            self.interrupt()
            self.stage = "no-hands"
            if self.missing_hand_frames >= self.rest_windows * self.stride:
                self.last_label = None
            return None
        self.missing_hand_frames = 0
        vec = normalize_frame(raw)
        self.buffer.append(vec)
        self.hand_presence.append(np.any(raw[:self.n_hand * self.dims].reshape(2, -1), axis=1))
        if timestamp_ms is not None:
            self.timestamps.append(timestamp_ms)
        self.frames_seen += 1
        self.frames_since_window += 1
        self.frames_since_emit += 1

        if len(self.buffer) < self.min_window_frames:
            self.stage = "collecting"
            return None
        stride = (self.short_stride or self.stride) if len(self.buffer) < self.window_frames else self.stride
        first_full_window = len(self.buffer) == self.window_frames and not self.full_window_seen
        if self.frames_since_window < stride and not first_full_window:
            return None
        elapsed_frames = min(self.frames_since_window, self.stride)
        self.frames_since_window = 0
        if len(self.buffer) == self.window_frames:
            self.full_window_seen = True

        motion = max(self._wrist_motion(), self._hand_motion())
        self.motion = motion
        if motion < self.motion_threshold:
            self.stage = "idle"
            # Hands are at rest -- but only SUSTAINED rest is a phrase boundary.
            #
            # Most signs have a hold partway through where the wrists barely
            # move, and clearing last_label on the first quiet window let that
            # hold reopen the debounce mid-sign. The next window then re-emitted
            # the sign already in progress, which is how one WANT became
            # "want want want want want" and the phrase never settled long
            # enough to be sent. Requiring several consecutive quiet windows
            # distinguishes a hold inside a sign from a pause between signs.
            self.candidate = None
            self.candidate_windows = 0
            self.evidence.clear()
            self.quiet_windows += 1
            self.quiet_frames += elapsed_frames
            if self.quiet_frames >= self.rest_windows * self.stride:
                self.last_label = None
            return None

        self.quiet_windows = 0
        self.quiet_frames = 0
        self.stage = "stabilizing"
        window = resample(np.stack(self.buffer), self.target_frames)
        return {"window": window, "motion": motion, "frames": len(self.buffer)}

    def accept(self, label: str, confidence: float, margin: float | None = None,
               *, window_frames: int | None = None) -> bool:
        """Decide whether a prediction should actually be emitted.

        Require three agreeing windows with at most one intervening miss.
        Only rest or a stable different sign releases a held label.
        """
        enough_context = window_frames is None or (
            isinstance(window_frames, int) and not isinstance(window_frames, bool)
            and window_frames >= self.min_window_frames
            and (window_frames >= self.window_frames or (isinstance(label, str) and label in self.short_window_labels)))
        valid = (isinstance(label, str) and bool(label.strip()) and enough_context
                 and math.isfinite(confidence) and 0 <= confidence <= 1
                 and confidence >= self.confidence_threshold
                 and margin is not None and math.isfinite(margin)
                 and 0 <= margin <= confidence and margin >= self.margin_threshold)
        # Real ELEVEN clips can end in a stable ONE reading inside the same sign.
        if valid and label in self.boundary_required_transitions.get(self.last_label, ()):
            self.evidence.clear()
            self.stage = 'held'
            return False
        self.evidence.append(label if valid else None)
        while len(self.evidence) > self.stability_windows + self.noise_windows:
            self.evidence.popleft()
        if not valid:
            self.stage = "uncertain" if enough_context else "collecting"
            return False
        self.candidate = label
        self.candidate_windows = sum(value == label for value in self.evidence)
        if self.candidate_windows < self.stability_windows:
            return False

        if label == self.last_label:
            self.stage = "held"
            return False

        self.last_label = label
        self.frames_since_emit = 0
        self.stage = "recognized"
        return True

    def reset(self) -> None:
        self.interrupt()
        self.frames_seen = 0
        self.frames_since_emit = 10**9
        self.last_label = None
        self.quiet_windows = 0
        self.candidate = None
        self.candidate_windows = 0
        self.last_timestamp_ms = None
        self.missing_hand_frames = 0
        self.stage = "no-hands"
        self.frame_interval_ms = None
