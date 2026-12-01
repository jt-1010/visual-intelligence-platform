"""The opt-in debug stream on /ws/sign: every evaluated window, not just emitted signs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from test_segmenter import make_frame  # noqa: E402

pytestmark = pytest.mark.skipif(
    not hasattr(main.PREDICTOR, "probs"), reason="needs the trained ONNX model"
)


def collect(debug: bool) -> tuple[dict, list[dict]]:
    with TestClient(main.app).websocket_connect("/ws/sign") as ws:
        status = ws.receive_json()
        if debug:
            ws.send_json({"type": "debug", "on": True})
        for t in range(60):
            ws.send_json({"lm": make_frame(t, moving=True)})
        # A reset round-trips nothing, so close after one more frame we can wait on.
        ws.send_json({"lm": [0.0]})
        messages = []
        while True:
            msg = ws.receive_json()
            if msg["type"] == "error":
                break
            messages.append(msg)
    return status, messages


def test_status_names_the_labels():
    status, _ = collect(debug=False)
    assert status["labels"] == main.PREDICTOR.labels
    assert 0 < status["threshold"] < 1


def test_debug_streams_every_window_with_all_probabilities():
    status, messages = collect(debug=True)
    debug = [m for m in messages if m["type"] == "debug"]
    assert debug, "moving hands should produce debug windows"
    assert all(len(m["probs"]) == len(status["labels"]) for m in debug)
    assert all(abs(sum(m["probs"]) - 1.0) < 0.01 for m in debug)
    assert all("motion" in m and "accepted" in m for m in debug)


def with_hand(frame: list[float], t: int) -> list[float]:
    frame = list(frame)
    for i in range(0, 63, 3):  # the first hand's 21 points, moving with the wrist
        frame[i], frame[i + 1] = 0.45 + 0.002 * i + 0.01 * (t % 7), 0.55
    return frame


def test_unsure_signing_ends_in_one_guess_offer():
    with TestClient(main.app).websocket_connect("/ws/sign") as ws:
        ws.receive_json()
        for t in range(120):
            ws.send_json({"lm": with_hand(make_frame(t, moving=True), t)})
        for t in range(20):  # hands drop out of view
            ws.send_json({"lm": make_frame(t, moving=False)})
        ws.send_json({"lm": [0.0]})
        messages = []
        while (msg := ws.receive_json())["type"] != "error":
            messages.append(msg)
    offers = [m for m in messages if m["type"] == "guess"]
    signs = [m for m in messages if m["type"] == "sign"]
    if signs:
        pytest.skip("the model was confident about the synthetic motion")
    assert len(offers) == 1
    assert len(offers[0]["options"]) == 3
    assert all(o["label"] in main.PREDICTOR.labels for o in offers[0]["options"])


def test_no_guess_without_hands_in_view():
    _, messages = collect(debug=False)
    assert not [m for m in messages if m["type"] == "guess"]


def test_no_debug_messages_unless_asked():
    _, messages = collect(debug=False)
    assert not [m for m in messages if m["type"] == "debug"]
