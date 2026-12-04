"""Evaluate the deployed ONNX model and controlled webcam stressors, without PyTorch.

python ml/asl/benchmark_live.py --output docs/evaluation/model-baseline.json

The default split reconstructs train.py's seed-0, 20% signer holdout. Legacy
artifacts have no training manifest, so this cannot prove pretraining exclusion.
Stressors are reproducible sensitivity experiments, not measured live accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "services" / "ml"))
from app.features import resample, spec  # noqa: E402


def holdout_indices(signers: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if not 0 < fraction < 1 or len(np.unique(signers)) < 2:
        raise ValueError("evaluation requires at least two signers and 0 < fraction < 1")
    unique = np.unique(signers)
    np.random.default_rng(seed).shuffle(unique)
    selected, count = [], 0
    for signer in unique:
        if count >= int(len(signers) * fraction) and selected:
            break
        selected.append(signer)
        count += int((signers == signer).sum())
    return np.flatnonzero(np.isin(signers, selected))


def probabilities(logits: np.ndarray) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] < 2 or not np.isfinite(logits).all():
        raise ValueError("expected finite (batch, classes >= 2) logits")
    z = logits.astype(np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def score(probs: np.ndarray, truth: np.ndarray, signers: np.ndarray,
          labels: list[str]) -> dict:
    predicted = probs.argmax(axis=1)
    correct = predicted == truth
    top = np.sort(probs, axis=1)
    confidence, margin = top[:, -1], top[:, -1] - top[:, -2]
    gates = []
    for threshold in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6):
        accepted = (confidence >= spec()["segmentation"]["confidence_threshold"]) & (margin >= threshold)
        gates.append({
            "margin_threshold": threshold,
            "coverage": float(accepted.mean()),
            "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
            "correct_retained": float(accepted[correct].mean()) if correct.any() else None,
            "errors_blocked": float((~accepted[~correct]).mean()) if (~correct).any() else None,
        })
    classes = []
    for index, label in enumerate(labels):
        mask = truth == index
        wrong = predicted[mask & ~correct]
        classes.append({
            "label": label, "clips": int(mask.sum()),
            "recall": float(correct[mask].mean()) if mask.any() else None,
            "most_confused_with": labels[int(np.bincount(wrong, minlength=len(labels)).argmax())] if len(wrong) else None,
        })
    per_signer = [{"signer": str(s), "clips": int((signers == s).sum()),
                   "accuracy": float(correct[signers == s].mean())} for s in np.unique(signers)]
    return {"clips": len(truth), "top1": float(correct.mean()),
            "top5": float((np.argsort(-probs, axis=1)[:, :5] == truth[:, None]).any(axis=1).mean()),
            "gates": gates, "per_class": classes, "per_signer": per_signer}


def stressors(x: np.ndarray, seed: int):
    yield "clean", x
    rng = np.random.default_rng(seed)
    for noise in (0.02, 0.05):
        yield f"gaussian_jitter_{noise}_shoulder_units", (x + rng.normal(0, noise, x.shape)).astype(np.float32)
    dropped = x.copy()
    dropped[:, 1::4] = dropped[:, ::4]
    yield "every_fourth_frame_held", dropped
    # The live 32-frame window often sees only part of an isolated training clip.
    for name, start in (("first_half", 0), ("last_half", x.shape[1] // 2)):
        yield name, np.stack([resample(clip[start:start + x.shape[1] // 2], x.shape[1]) for clip in x]).astype(np.float32)
    yield "transition_window", np.concatenate((x[:, :1].repeat(16, axis=1), x[:, :16]), axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="citizen_vocab")
    ap.add_argument("--prepared", type=Path, default=ROOT / "data" / "prepared")
    ap.add_argument("--artifacts", type=Path, default=ROOT / "ml" / "asl" / "artifacts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    import onnxruntime as ort

    x = np.load(args.prepared / f"{args.data}_X.npy", mmap_mode="r")
    y = np.load(args.prepared / f"{args.data}_y.npy")
    signers = np.load(args.prepared / f"{args.data}_signers.npy")
    source_labels = json.loads((args.prepared / f"{args.data}_labels.json").read_text())
    labels = json.loads((args.artifacts / "labels.json").read_text())
    # Match the deployed merged vocabulary by name; never compare numeric ids
    # from an 84-class dataset directly with ids from a 64-class model.
    bases = [re.sub(r"_?\d+$", "", label) for label in source_labels]
    if set(bases) != set(labels):
        raise ValueError("dataset vocabulary does not match the deployed labels")
    truth = np.array([labels.index(bases[int(index)]) for index in y])
    indices = holdout_indices(signers, args.val_frac, args.seed)
    manifest_path = args.artifacts / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    training = manifest.get("training") or {}
    if training.get("data") and training["data"] != args.data:
        raise ValueError("dataset differs from the artifact's recorded training dataset")
    if training.get("validation_signers"):
        indices = np.flatnonzero(np.isin(signers, training["validation_signers"]))
        if len(indices) == 0:
            raise ValueError("recorded validation signers are absent from this dataset")
    model_path = args.artifacts / "sign_classifier.onnx"
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    report = {
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "dataset": args.data, "dataset_clips": len(x), "classes": len(labels),
        "seed": args.seed, "validation_fraction": args.val_frac,
        "training": training or None,
        "split": "reconstructed signer holdout; legacy checkpoint/pretraining provenance is unverified",
        "validation_signers": np.unique(signers[indices]).tolist(),
        "caveat": "Synthetic stressors measure sensitivity, not live webcam precision/recall. Threshold comparisons use validation data, not an independent test set.",
        "experiments": {},
    }
    for name, inputs in stressors(np.asarray(x[indices]), args.seed):
        started = time.perf_counter()
        logits = np.concatenate([session.run(None, {input_name: inputs[i:i + 32].astype(np.float32)})[0]
                                 for i in range(0, len(inputs), 32)])
        result = score(probabilities(logits), truth[indices], signers[indices], labels)
        result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        report["experiments"][name] = result
        print(f"{name}: top1={result['top1']:.4f}, n={result['clips']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
