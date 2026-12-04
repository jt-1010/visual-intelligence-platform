"""Train on real browser-derived causal windows, with explicit contrast classes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stream_dataset import CALIBRATION_SIGNERS, CONTRASTS, FOCUS, LABELS, ROOT
from train_focus import FocusClassifier, augment
from shape_model import ShapeClassifier


def recover_metrics(probability, truth, focus_indices, threshold=.7):
    prediction = probability.argmax(1)
    sorted_p = np.sort(probability, axis=1)
    accepted = np.isin(prediction, focus_indices) & (sorted_p[:, -1] >= threshold) & (sorted_p[:, -1] - sorted_p[:, -2] >= .2)
    foreground = np.isin(truth, focus_indices)
    per_class = {LABELS[index]: {'windows': int((truth == index).sum()),
        'correct_accepted': int((accepted & (prediction == truth) & (truth == index)).sum())} for index in focus_indices}
    recall = [row['correct_accepted'] / row['windows'] for row in per_class.values() if row['windows']]
    return {'macro_accepted_recall': float(np.mean(recall)),
            'wrong_foreground_rate': float((accepted & (prediction != truth) & foreground).sum() / max(1, foreground.sum())),
            'background_false_rate': float((accepted & ~foreground).sum() / max(1, (~foreground).sum())),
            'accepted_precision': float((accepted & (prediction == truth)).sum() / max(1, accepted.sum())), 'per_class': per_class}


def checkpoint_score(result):
    recalls = [row['correct_accepted'] / row['windows'] for row in result['per_class'].values() if row['windows']]
    # The weakest target matters: a number-only checkpoint cannot pass as a
    # sandwich recognizer just because numbers make up eight of nine classes.
    return min(recalls) + .25 * float(np.mean(recalls)) - 2 * result['background_false_rate'] - 2 * result['wrong_foreground_rate']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--no-angles', action='store_true')
    parser.add_argument('--shape-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(args.seed); torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    data = np.load(args.data)
    assert data['labels'].tolist() == LABELS, 'Dataset label ordering changed'
    x, y, signers, files = data['X'], data['y'], data['signers'], data['files']
    assert x.shape[1:] == (32, 153) and np.isfinite(x).all(), 'Invalid causal geometry'
    held = set(json.loads((ROOT / 'docs/evaluation/model-baseline.json').read_text())['validation_signers'])
    validation_signers = CALIBRATION_SIGNERS
    training = np.flatnonzero(~np.isin(signers, sorted(held)))
    validation = np.flatnonzero(np.isin(signers, sorted(validation_signers)))
    test = np.flatnonzero(np.isin(signers, sorted(held - validation_signers)))
    assert len(training) and len(validation) and len(test)
    assert not set(files[training]) & set(files[validation]), 'Source recording leakage'
    assert not set(signers[training]) & held, 'Signer leakage'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    xt = torch.from_numpy(x[training]).to(device); yt = torch.from_numpy(y[training]).long().to(device)
    xv = torch.from_numpy(x[validation]).to(device); xv_truth = y[validation]
    x_test = torch.from_numpy(x[test]).to(device)
    classes = [(yt == index).nonzero().flatten() for index in range(len(LABELS))]
    assert all(len(pool) for pool in classes), 'Some training classes have no usable hand windows'
    pools = torch.cat(classes)
    counts = torch.tensor([len(pool) for pool in classes], device=device)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
    recover_labels = [label for label in FOCUS if label != 'sandwich'] if args.shape_only else FOCUS
    focus_indices = [LABELS.index(label) for label in recover_labels]
    assert all(np.any(xv_truth == index) for index in focus_indices), 'A calibration target has no usable windows'
    number_categories = torch.tensor([LABELS.index(label) for label in FOCUS if label != 'sandwich'], device=device)
    contrast_categories = torch.tensor([LABELS.index(label) for label in CONTRASTS], device=device)
    factory = ShapeClassifier if args.shape_only else FocusClassifier
    model = factory(angles=not args.no_angles, spatial=not args.shape_only, recent=True, num_classes=len(LABELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'checkpoints').mkdir(exist_ok=True)
    sources = {'training_source.py': Path(__file__), 'model_source.py': ROOT / 'ml/asl/train_focus.py'}
    if args.shape_only: sources['shape_source.py'] = ROOT / 'ml/asl/shape_model.py'
    for filename, source in sources.items():
        target = args.output / filename
        content = source.read_text()
        if args.resume and target.is_file():
            assert target.read_text() == content, 'Cannot resume changed model or training source'
        else: target.write_text(content)
    print(json.dumps({'device': str(device), 'train_windows': len(training), 'validation_windows': len(validation),
        'test_windows': len(test), 'counts': dict(zip(LABELS, counts.cpu().tolist()))}), flush=True)

    def probabilities(tensor):
        model.eval()
        with torch.inference_mode():
            return np.concatenate([model(batch).softmax(-1).cpu().numpy() for batch in tensor.split(512)])

    best, best_state, best_epoch, stale = -float('inf'), None, 0, 0
    history, first_epoch = [], 1
    resume_path = args.output / 'resume.pt'
    identity = {'data': hashlib.sha256(args.data.read_bytes()).hexdigest(), 'labels': LABELS,
        'source': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'seed': args.seed,
        'epochs': args.epochs, 'shape_only': args.shape_only, 'no_angles': args.no_angles,
        'model_source': hashlib.sha256((ROOT / 'ml/asl/train_focus.py').read_bytes()).hexdigest(),
        'shape_source': hashlib.sha256((ROOT / 'ml/asl/shape_model.py').read_bytes()).hexdigest()}
    if args.resume and resume_path.is_file():
        saved = torch.load(resume_path, map_location='cpu', weights_only=True)
        assert saved['identity'] == identity, 'Cannot resume changed training data, recipe or code'
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['rng'])
        if device.type == 'cuda': torch.cuda.set_rng_state_all(saved['cuda_rng'])
        best, best_state, best_epoch, stale = saved['best'], saved['best_state'], saved['best_epoch'], saved['stale']
        history, first_epoch = saved['history'], saved['epoch'] + 1
        print(json.dumps({'resuming_at_epoch': first_epoch}), flush=True)
    epoch = first_epoch - 1
    pending_epochs = range(first_epoch, args.epochs + 1) if not (epoch >= 60 and stale >= 15) else []
    for epoch in pending_epochs:
        model.train(); losses = []
        for _ in range(64):
            category = torch.cat((yt.new_zeros(40), yt.new_full((16,), LABELS.index('sandwich')),
                number_categories[torch.randint(len(number_categories), (48,), device=device)],
                contrast_categories[torch.randint(len(contrast_categories), (24,), device=device)]))
            chosen = pools[offsets[category] + (torch.rand(128, device=device) * counts[category]).long()]
            # Timing variation already comes from real causal windows. Cropping
            # these again can turn a partly seen gesture into a mislabeled pose.
            xb = augment(xt[chosen], temporal=False)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yt[chosen], label_smoothing=.03)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step(); losses.append(loss.item())
        scheduler.step()
        if epoch == 1 or epoch % 5 == 0:
            result = recover_metrics(probabilities(xv), xv_truth, focus_indices)
            score = checkpoint_score(result)
            row = {'epoch': epoch, 'loss': float(np.mean(losses)), 'score': score, **result}
            history.append(row); print(json.dumps({k: v for k, v in row.items() if k != 'per_class'}), flush=True)
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            torch.save({'state_dict': state, 'epoch': epoch, 'validation': result,
                'angles': not args.no_angles, 'spatial': not args.shape_only, 'recent': True, 'shape_only': args.shape_only, 'recover_labels': recover_labels, 'labels': LABELS},
                args.output / 'checkpoints' / f'epoch-{epoch:03}.pt')
            if score > best:
                best, best_epoch, stale = score, epoch, 0
                best_state = state
            else: stale += 1
        temporary = resume_path.with_suffix('.pt.tmp')
        torch.save({'identity': identity, 'epoch': epoch, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
            'best': best, 'best_state': best_state, 'best_epoch': best_epoch, 'stale': stale, 'history': history}, temporary)
        temporary.replace(resume_path)
        if epoch >= 60 and stale >= 15: break
    model.load_state_dict(best_state)
    validation_metrics = recover_metrics(probabilities(xv), xv_truth, focus_indices)
    test_metrics = recover_metrics(probabilities(x_test), y[test], focus_indices)
    model = model.cpu().eval()
    torch.save({'state_dict': model.state_dict(), 'labels': LABELS, 'angles': not args.no_angles, 'spatial': not args.shape_only, 'recent': True, 'shape_only': args.shape_only}, args.output / 'focus_classifier.pt')
    model_path = args.output / 'focus_classifier.onnx'
    torch.onnx.export(model, torch.randn(1, 32, 153), str(model_path), input_names=['landmarks'], output_names=['logits'],
        dynamic_axes={'landmarks': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=18, dynamo=False)
    import onnxruntime as ort
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model_path), sess_options=options)
    worst = 0
    for size in (1, 2, 8, 64):
        sample = torch.from_numpy(rng.normal(size=(size, 32, 153)).astype(np.float32))
        with torch.inference_mode(): expected = model(sample).numpy()
        actual = session.run(None, {'landmarks': sample.numpy()})[0]
        worst = max(worst, float(np.max(np.abs(expected - actual))))
    assert worst < 1e-4, f'ONNX mismatch: {worst}'
    manifest = {'labels': LABELS, 'recover_labels': recover_labels, 'seed': args.seed, 'best_epoch': best_epoch,
        'epochs_completed': epoch, 'angles': not args.no_angles, 'spatial': not args.shape_only, 'recent': True, 'shape_only': args.shape_only, 'initialization': 'from scratch',
        'source': 'Real videos extracted by the production browser LandmarkEngine, causal serving windows. Explicit contrast classes. Missing-hand-preserving augmentation.',
        'selection': 'Minimum per-target accepted recall plus 0.25 macro recall, minus twice background false rate and twice wrong foreground rate. Full-video release gates remain mandatory.',
        'batch_composition': {'other': 40, 'sandwich': 16, 'numbers': 48, 'known_contrasts': 24},
        'focus_threshold': .7, 'short_stride_frames': 2,
        'dataset_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'dataset_summary': json.loads(args.data.with_suffix('.json').read_text()),
        'preprocessing_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ('ml/feature_spec.json', 'services/ml/app/features.py', 'services/ml/app/segmenter.py',
                'web/lib/mediapipe/landmarks.ts', 'web/lib/mediapipe/hands.ts',
                'web/public/models/hand_landmarker.task', 'web/public/models/pose_landmarker_lite.task')},
        'train_signers': sorted(set(signers[training])), 'validation_signers': sorted(validation_signers), 'test_signers': sorted(held - validation_signers),
        'training_clips': len(set(files[training])), 'validation': validation_metrics, 'test': test_metrics,
        'history': history, 'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(), 'onnx_max_error': worst,
        'caveat': 'Window metrics are calibration diagnostics, not video or live-human accuracy. Release requires full stream replay and real-time camera verification.'}
    (args.output / 'focus_labels.json').write_text(json.dumps(LABELS, indent=2) + '\n')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'best_epoch': best_epoch, 'validation': validation_metrics, 'test': test_metrics}), flush=True)


if __name__ == '__main__': main()
