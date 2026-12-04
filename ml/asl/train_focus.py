"""Train a hand-geometry number/SANDWICH specialist with an explicit other class.

The legacy ordering model remains intact. Training excludes every signer in
the documented 588-clip holdout; no recorded browser regression is training data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
LABELS = ['other', 'one', 'two', 'three', 'four', 'six', 'seven', 'eight', 'nine', 'sandwich']


class FocusClassifier(nn.Module):
    def __init__(self, angles=False, num_classes=len(LABELS), spatial=False, recent=False):
        super().__init__()
        self.angles = angles
        self.spatial = spatial
        self.recent = recent
        self.frame = nn.Sequential(nn.Linear(161 + (54 if angles else 0) + (35 if spatial else 0), 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.15), nn.Linear(160, 128), nn.GELU())
        self.temporal = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(), nn.Conv1d(128, 128, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(512 if recent else 256, 128), nn.GELU(), nn.Dropout(.2), nn.Linear(128, num_classes))

    def forward(self, x):
        hands = x[:, :, :126].reshape(-1, 32, 2, 21, 3)
        relative = hands - hands[:, :, :, :1]
        scale = relative[:, :, :, 9, :2].square().sum(-1, keepdim=True).sqrt().clamp(min=.025)
        present = (relative.abs().sum((-1, -2)) > .001).to(x.dtype)
        geometry = (relative / scale.unsqueeze(-1)).clamp(-5, 5) * present[:, :, :, None, None]
        wrists = hands[:, :, :, 0] * present[:, :, :, None]
        features = [geometry.flatten(2), wrists.flatten(2), present, x[:, :, 126:]]
        norm = lambda points: points.square().sum(-1).clamp(min=1e-6).sqrt()
        if self.angles:
            # Joint bends and normalized fingertip distances reduce the amount
            # a small dataset must teach the network about rotation and scale.
            a = geometry[:, :, :, [0, 1, 2, 0, 5, 6, 0, 9, 10, 0, 13, 14, 0, 17, 18]]
            b = geometry[:, :, :, [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]]
            c = geometry[:, :, :, [2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]]
            u, v = a - b, c - b
            bends = ((u * v).sum(-1) / (norm(u) * norm(v))).clamp(-1, 1)
            touch = norm(geometry[:, :, :, [8, 12, 16, 20]] - geometry[:, :, :, 4:5])
            extension = (norm(geometry[:, :, :, [4, 8, 12, 16, 20]]) / norm(geometry[:, :, :, [2, 6, 10, 14, 18]])).clamp(max=5)
            separation = norm(geometry[:, :, :, [8, 12, 16]] - geometry[:, :, :, [12, 16, 20]])
            descriptors = torch.cat((bends, touch, extension, separation), -1) * present[:, :, :, None]
            features.append(descriptors.flatten(2))
        if self.spatial:
            # Keep signing location as well as scale-invariant finger shape.
            # Hand and pose z use different origins, so compare face distance in xy.
            tips = hands[:, :, :, [4, 8, 12, 16, 20], :2]
            nose = x[:, :, 126:128]
            face = (tips - nose[:, :, None, None]) * present[:, :, :, None, None]
            face_distance = norm(face) * present[:, :, :, None]
            palm_size = scale.squeeze(-1) * present
            separation = (wrists[:, :, 0, :2] - wrists[:, :, 1, :2]) * present.prod(-1)[:, :, None]
            features.extend((face.flatten(2), face_distance.flatten(2), palm_size,
                             separation, norm(separation)[:, :, None] * present.prod(-1)[:, :, None]))
        features = torch.cat(features, dim=-1)
        encoded = self.temporal(self.frame(features).transpose(1, 2))
        pooled = [encoded.mean(-1), encoded.amax(-1)]
        if self.recent:
            pooled.extend((encoded[:, :, -8:].mean(-1), encoded[:, :, -1]))
        return self.head(torch.cat(pooled, dim=-1))


def active_window(clip: np.ndarray) -> np.ndarray:
    """Match the serving buffer: collect tracked hands, rather than long lead-in."""
    hands = clip[:, :126].reshape(-1, 2, 21, 3)
    visible = np.linalg.norm(hands - hands[:, :, :1], axis=-1).max(axis=(1, 2)) > .02
    indices = np.flatnonzero(visible)
    if len(indices) < 3:
        return clip
    start, stop = max(0, indices[0] - 1), min(len(clip), indices[-1] + 2)
    window = clip[start:stop]
    positions = np.linspace(0, len(window) - 1, 32)
    low = positions.astype(int); high = np.minimum(low + 1, len(window) - 1)
    weight = (positions - low)[:, None]
    return (window[low] * (1 - weight) + window[high] * weight).astype(np.float32)


def augment(x, generator=None, whole_fraction=0.0, temporal=True):
    """Match partial camera windows, handedness, viewpoint, and missing-hand loss."""
    x = x.clone()
    batch = len(x)
    # Real windows rarely begin at an isolated clip's annotated start.
    lengths = torch.randint(8, 33, (batch,), device=x.device, generator=generator) if temporal else torch.full((batch,), 32, device=x.device)
    if temporal and whole_fraction:
        lengths = torch.where(torch.rand(batch, device=x.device, generator=generator) < whole_fraction, 32, lengths)
    starts = (torch.rand(batch, device=x.device, generator=generator) * (33 - lengths)).long()
    positions = starts[:, None] + torch.linspace(0, 1, 32, device=x.device)[None] * (lengths[:, None] - 1)
    low = positions.long()
    high = (low + 1).clamp(max=31)
    rows = torch.arange(batch, device=x.device)[:, None]
    weight = (positions - low)[:, :, None]
    x = x[rows, low] * (1 - weight) + x[rows, high] * weight
    points = x.reshape(batch, 32, 51, 3)
    # Mirroring with left/right exchange keeps the physical hand convention.
    mirror = torch.rand(batch, device=x.device, generator=generator) < .5
    reflected = points.clone()
    reflected[:, :, :, 0] *= -1
    reflected[:, :, :21] = points[:, :, 21:42] * points.new_tensor([-1, 1, 1])
    reflected[:, :, 21:42] = points[:, :, :21] * points.new_tensor([-1, 1, 1])
    reflected[:, :, 43:51:2] = points[:, :, 44:51:2] * points.new_tensor([-1, 1, 1])
    reflected[:, :, 44:51:2] = points[:, :, 43:51:2] * points.new_tensor([-1, 1, 1])
    points = torch.where(mirror[:, None, None, None], reflected, points)
    points *= .8 + torch.rand(batch, 1, 1, 3, device=x.device, generator=generator) * .4
    # Missing raw hands become 21 identical normalized points, not zero geometry.
    hand = points[:, :, :42].reshape(batch, 32, 2, 21, 3)
    visible = (hand - hand[:, :, :, :1]).abs().sum((-1, -2)) > .001
    draw = torch.rand(batch, 1, 1, 1, 1, device=x.device, generator=generator)
    dropout = torch.cat((draw < .08, (draw >= .08) & (draw < .16)), dim=2)
    # Simulate one occluded hand only when another remains observable.
    dropout = dropout & visible.flip(-1)[:, :, :, None, None]
    hand = torch.where(dropout, hand[:, :, :, :1], hand)
    points[:, :, :42] = hand.flatten(2, 3)
    noise = torch.randn(points.shape, device=x.device, generator=generator) * .003
    # An absent normalized hand has 21 identical points. Independent jitter
    # would turn it into a fictitious detected hand in every training frame.
    visible = (hand - hand[:, :, :, :1]).abs().sum((-1, -2)) > .001
    hand_noise = noise[:, :, :42].reshape(batch, 32, 2, 21, 3)
    hand_noise *= visible[:, :, :, None, None]
    return (points + noise).reshape(batch, 32, 153)


def metrics(model, x, truth):
    probabilities = []
    with torch.inference_mode():
        for batch in x.split(512):
            probabilities.append(model(batch).softmax(-1).cpu().numpy())
    p = np.concatenate(probabilities)
    prediction = p.argmax(1)
    results = {'top1': float((prediction == truth).mean()), 'per_class': {label: {'clips': int((truth == i).sum()),
        'recall': float((prediction[truth == i] == i).mean()) if (truth == i).any() else None} for i, label in enumerate(LABELS)}}
    return results, p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--output', type=Path, default=ROOT / 'data/evaluation/focus')
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--recipe', choices=['balanced', 'hard-negatives'], default='balanced')
    ap.add_argument('--active-windows', action='store_true')
    ap.add_argument('--angles', action='store_true')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source = ROOT / 'data/prepared'
    labels = json.loads((source / 'citizen_full_labels.json').read_text())
    raw_y = np.load(source / 'citizen_full_y.npy')
    signers = np.load(source / 'citizen_full_signers.npy')
    y = np.array([LABELS.index(re.sub(r'_?\d+$', '', labels[i])) if re.sub(r'_?\d+$', '', labels[i]) in LABELS else 0 for i in raw_y])
    held = json.loads((ROOT / 'docs/evaluation/model-baseline.json').read_text())['validation_signers']
    validation_signers = ['P7', 'P14', 'P30', 'P36', 'P10', 'P11', 'P20', 'P21']
    test_signers = sorted(set(held) - set(validation_signers))
    train = np.flatnonzero(~np.isin(signers, held))
    validation = np.flatnonzero(np.isin(signers, validation_signers))
    test = np.flatnonzero(np.isin(signers, test_signers))
    assert not (set(signers[train]) & set(held)), 'Signer leakage'
    assert not (set(validation_signers) & set(test_signers)), 'Validation/test leakage'
    X = np.load(source / 'citizen_full_X.npy', mmap_mode='r')
    def selected_features(indices):
        data = np.array(X[indices], copy=True)
        if args.active_windows:
            for i in range(len(data)):
                data[i] = active_window(data[i])
        return torch.from_numpy(data).to(device)
    xt = selected_features(train)
    yt = torch.from_numpy(y[train]).to(device)
    # Keep validation all focus examples and a deterministic broad negative set.
    def evaluation(indices):
        focus = indices[y[indices] != 0]
        other = rng.choice(indices[y[indices] == 0], min(2500, int((y[indices] == 0).sum())), replace=False)
        selected = np.concatenate((focus, other))
        return selected_features(selected), y[selected]
    xv, yv = evaluation(validation)
    x_test, y_test = evaluation(test)
    classes = [(yt == i).nonzero().flatten() for i in range(len(LABELS))]
    assert all(len(indices) for indices in classes), 'A focus class has no training examples'
    pool = torch.cat(classes)
    counts = torch.tensor([len(v) for v in classes], device=device)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
    print(json.dumps({'device': str(device), 'train': len(train), 'validation': len(yv), 'test': len(y_test), 'training_counts': [len(v) for v in classes], 'validation_signers': validation_signers, 'test_signers': test_signers}), flush=True)
    model = FocusClassifier(angles=args.angles).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    hard_other = classes[0]
    best, best_state = -1, None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _ in range(64):
            category = torch.randint(1, len(LABELS), (128,), device=device)
            category[:64] = 0
            chosen = pool[offsets[category] + (torch.rand(128, device=device) * counts[category]).long()]
            if args.recipe == 'hard-negatives':
                chosen[:32] = hard_other[torch.randint(len(hard_other), (32,), device=device)]
            xb = augment(xt[chosen], whole_fraction=.4 if args.recipe == 'hard-negatives' or args.active_windows else 0)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yt[chosen], label_smoothing=.025)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
        if args.recipe == 'hard-negatives' or args.active_windows:
            scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            result, p = metrics(model, xv, yv)
            focus_recall = np.mean([result['per_class'][label]['recall'] for label in LABELS[1:]])
            other_recall = result['per_class']['other']['recall']
            # Unknown activations must not be traded cheaply for extra recall.
            score = focus_recall + (5 if args.recipe == 'hard-negatives' else 2 if args.active_windows else 1) * other_recall
            row = {'epoch': epoch, 'loss': float(np.mean(losses)), 'focus_macro_recall': float(focus_recall), 'other_recall': other_recall}
            history.append(row)
            print(json.dumps(row), flush=True)
            if score > best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if args.recipe == 'hard-negatives' and epoch % 10 == 0:
                with torch.inference_mode():
                    difficulty = torch.cat([model(xt[indices]).softmax(-1)[:, 1:].amax(-1) for indices in classes[0].split(512)])
                    hard_other = classes[0][difficulty.topk(min(3000, len(difficulty))).indices]
    model.load_state_dict(best_state)
    model.eval()
    validation_result, validation_p = metrics(model, xv, yv)
    test_result, test_p = metrics(model, x_test, y_test)
    args.output.mkdir(parents=True, exist_ok=True)
    model = model.cpu()
    torch.save({'state_dict': model.state_dict(), 'labels': LABELS, 'angles': args.angles}, args.output / 'focus_classifier.pt')
    torch.onnx.export(model, torch.randn(1, 32, 153), str(args.output / 'focus_classifier.onnx'), input_names=['landmarks'], output_names=['logits'], dynamic_axes={'landmarks': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=18, dynamo=False)
    import onnxruntime as ort
    session = ort.InferenceSession(str(args.output / 'focus_classifier.onnx'))
    worst = 0
    for size in (1, 2, 8, 64):
        sample = torch.randn(size, 32, 153)
        with torch.inference_mode():
            expected = model(sample).numpy()
        actual = session.run(None, {'landmarks': sample.numpy()})[0]
        worst = max(worst, float(np.abs(expected - actual).max()))
    assert worst < 1e-4, f'Export mismatch: {worst}'
    report = {'labels': LABELS, 'seed': args.seed, 'recipe': args.recipe, 'active_windows': args.active_windows, 'joint_descriptors': args.angles, 'initialization': 'from scratch, no pretrained weights', 'train_signers': sorted(set(signers[train])), 'validation_signers': validation_signers, 'test_signers': test_signers,
              'source': 'citizen_full prepared arrays; legacy MediaPipe extraction, repaired hand order not yet regenerated', 'browser_traces_used_for_training': False,
              'validation': validation_result, 'test': test_result, 'history': history, 'onnx_max_error': worst,
              'model_sha256': hashlib.sha256((args.output / 'focus_classifier.onnx').read_bytes()).hexdigest()}
    for name, p, truth in (('validation', validation_p, yv), ('test', test_p, y_test)):
        gates = []
        for threshold in (.5, .7, .8, .85, .9, .95):
            predicted = p.argmax(1)
            accepted = (predicted != 0) & (p.max(1) >= threshold)
            gates.append({'threshold': threshold, 'focus_correct_accepted': int(((predicted == truth) & (truth != 0) & accepted).sum()), 'focus_clips': int((truth != 0).sum()),
                          'wrong_focus_accepted': int(((predicted != truth) & accepted).sum()), 'unknown_false_accepted': int((accepted & (truth == 0)).sum()), 'unknown_clips': int((truth == 0).sum())})
        report[name]['gates'] = gates
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'focus_labels.json').write_text(json.dumps(LABELS, indent=2) + '\n')
    print(json.dumps({'validation': validation_result, 'test': test_result}), flush=True)


if __name__ == '__main__':
    main()
