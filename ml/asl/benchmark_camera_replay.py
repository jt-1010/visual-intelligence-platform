"""Compare temporal gates on locally captured browser-camera landmarks.

First run web/scripts/benchmark-camera.mjs. Coordinates remain under ignored
data/evaluation/camera; this report contains only aggregate predictions.
This is calibration on a small selected sample, not independent live accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "services/ml"))
from app.predictor import OnnxPredictor  # noqa: E402
from app.segmenter import SignSegmenter  # noqa: E402


def replay(frames: list[dict], predictor, minimum: int, *, confidence: float = 0.4,
           margin: float = 0.2, stability: int = 3, restrict_short: bool = False) -> dict:
    segmenter = SignSegmenter()
    segmenter.min_window_frames = minimum
    segmenter.confidence_threshold = confidence
    segmenter.margin_threshold = margin
    segmenter.stability_windows = stability
    emitted = []
    guesses: dict[str, int] = {}
    candidates = 0
    for frame in frames:
        if frame.get("type") == "reset":
            segmenter.reset()
            continue
        candidate = segmenter.push(frame["lm"], frame["timestampMs"])
        if candidate is None:
            continue
        candidates += 1
        prediction = predictor.predict(candidate["window"])
        guesses[prediction.label] = guesses.get(prediction.label, 0) + 1
        if segmenter.accept(prediction.label, prediction.confidence, prediction.margin,
                            window_frames=candidate["frames"] if restrict_short else None):
            emitted.append({"label": prediction.label, "confidence": prediction.confidence,
                            "margin": prediction.margin, "timestampMs": frame["timestampMs"]})
    return {"candidates": candidates, "signs": emitted, "guesses": guesses}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, default=ROOT / "data/evaluation/camera")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, help="Restrict to a separate calibration or validation manifest")
    ap.add_argument("--production-only", action="store_true", help="Evaluate the deployed short-sign policy only")
    args = ap.parse_args()
    clips = [json.loads(path.read_text()) for path in sorted(args.traces.glob("*.json"))]
    if args.manifest:
        wanted = {clip["file"] for clip in json.loads(args.manifest.read_text())}
        clips = [clip for clip in clips if clip["file"] in wanted]
    if not clips:
        ap.error("No camera traces found")
    predictor = OnnxPredictor()
    report = {"clips": len(clips), "clips_with_recorded_resets": sum(any(frame.get("type") == "reset" for frame in clip["landmarks"]) for clip in clips),
              "caveat": "Selected ASL Citizen browser captures, not general live accuracy. Legacy training exclusion is unverified. Initial calibration traces omitted reset messages; later validation traces include them. Unknown-sign tests are a small sensitivity check, not a population precision estimate.", "experiments": {}}
    settings = [(str(minimum), minimum, 0.4, 0.2, 3, False) for minimum in (32, 24, 20, 16, 12, 8, 4)]
    settings += [(f"{minimum}-conf{confidence}-margin{margin}-stable{stability}", minimum, confidence, margin, stability, False)
                 for minimum, confidence, margin, stability in (
                     (4, 0.4, 0.2, 2), (4, 0.3, 0.1, 3), (8, 0.6, 0.3, 2),
                     (4, 0.6, 0.3, 2), (4, 0.8, 0.5, 2))]
    settings += [("short-signs-only", 4, 0.4, 0.2, 3, True)]
    if args.production_only:
        settings = settings[-1:]
    for name, minimum, confidence, margin, stability, restricted in settings:
        results = []
        for clip in clips:
            result = replay(clip["landmarks"], predictor, minimum, confidence=confidence, margin=margin, stability=stability, restrict_short=restricted)
            result.update({key: clip[key] for key in ("file", "label", "signer", "split")})
            result["correct"] = any(sign["label"] == clip["label"] for sign in result["signs"])
            result["unknown"] = clip.get("unknown", False)
            result["wrong"] = [sign["label"] for sign in result["signs"] if sign["label"] != clip["label"]]
            results.append(result)
        summary = {"clips": len(results), "correct": sum(item["correct"] for item in results),
                   "wrong_events": sum(len(item["wrong"]) for item in results),
                   "no_events": sum(not item["signs"] for item in results),
                   "unknown_clips": sum(item["unknown"] for item in results),
                   "unknown_false_activations": sum(item["unknown"] and bool(item["signs"]) for item in results)}
        report["experiments"][name] = {"summary": summary, "results": results}
        print(name, json.dumps(summary), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
