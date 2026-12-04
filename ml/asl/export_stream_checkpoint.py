"""Export a retained causal checkpoint for real-video calibration, without promoting it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from stream_dataset import LABELS, ROOT
from train_focus import FocusClassifier
from shape_model import ShapeClassifier


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    assert (args.run / 'model_source.py').read_text() == (ROOT / 'ml/asl/train_focus.py').read_text(), 'Model implementation changed since training'
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert checkpoint['labels'] == LABELS, 'Checkpoint vocabulary changed'
    if checkpoint.get('shape_only'):
        assert (args.run / 'shape_source.py').read_text() == (ROOT / 'ml/asl/shape_model.py').read_text(), 'Shape model implementation changed since training'
    factory = ShapeClassifier if checkpoint.get('shape_only') else FocusClassifier
    model = factory(angles=checkpoint['angles'], spatial=checkpoint['spatial'],
                            recent=checkpoint['recent'], num_classes=len(LABELS)).eval()
    model.load_state_dict(checkpoint['state_dict'])
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'focus_classifier.onnx'
    torch.onnx.export(model, torch.zeros(1, 32, 153), str(path), input_names=['landmarks'], output_names=['logits'],
        dynamic_axes={'landmarks': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=18, dynamo=False)
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options)
    rng = np.random.default_rng(515)
    worst = 0
    for size in (1, 2, 8, 64):
        x = rng.normal(size=(size, 32, 153)).astype(np.float32)
        x[0, :, :126] = 0
        with torch.inference_mode():
            expected = model(torch.from_numpy(x)).numpy()
        actual = session.run(None, {'landmarks': x})[0]
        worst = max(worst, float(np.max(np.abs(actual - expected))))
        assert actual.shape == (size, len(LABELS)) and np.isfinite(actual).all()
    assert worst < 1e-4, f'ONNX parity failed: {worst}'
    original = json.loads((args.run / 'manifest.json').read_text())
    manifest = {key: value for key, value in original.items() if key not in ('best_epoch', 'validation', 'test', 'selection', 'model_sha256', 'onnx_max_error')}
    manifest.update({'window_selected_epoch': original['best_epoch'], 'checkpoint_epoch': checkpoint['epoch'],
        'selection': 'Unselected checkpoint exported for calibration. No production promotion implied.',
        'checkpoint_window_validation_at_0.7': checkpoint['validation'],
        'training_manifest_sha256': hashlib.sha256((args.run / 'manifest.json').read_bytes()).hexdigest(),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'model_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'onnx_max_error': worst})
    (args.output / 'focus_labels.json').write_text(json.dumps(LABELS, indent=2) + '\n')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'checkpoint_epoch': checkpoint['epoch'], 'model_sha256': manifest['model_sha256'], 'onnx_max_error': worst}), flush=True)


if __name__ == '__main__': main()
