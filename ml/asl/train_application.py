"""Train the complete recorded application vocabulary; never select on test people."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stream_dataset import ROOT, FOCUS
from train_focus import FocusClassifier, augment


def initialize(model, checkpoint, labels):
    """Copy shared geometry and match output rows by word, never by index."""
    source = checkpoint['state_dict']
    state = model.state_dict()
    old_labels = checkpoint['labels']
    copied = []
    for key, value in source.items():
        if key not in state: continue
        if key in ('head.3.weight', 'head.3.bias'):
            assert value.shape[0] == len(old_labels) and state[key].shape[0] == len(labels)
            for word in set(old_labels) & set(labels):
                state[key][labels.index(word)] = value[old_labels.index(word)]
            copied.append(key)
        elif state[key].shape == value.shape:
            state[key] = value.clone(); copied.append(key)
    assert copied, 'Initializer shares no parameters'
    model.load_state_dict(state)
    return copied


def metrics(probabilities, truth, labels, cut=.7):
    order = np.argsort(probabilities, axis=1)
    pred = order[:, -1]
    top = probabilities[np.arange(len(pred)), pred]
    margin = top - probabilities[np.arange(len(pred)), order[:, -2]]
    accepted = (pred != 0) & (top >= cut) & (margin >= .2)
    rows = {word: {'windows': int((truth == i).sum()),
                  'correct': int(((truth == i) & (pred == i) & accepted).sum())} for i, word in enumerate(labels[1:], 1)}
    recall = [row['correct'] / row['windows'] for row in rows.values() if row['windows']]
    wrong = float((accepted & (pred != truth)).sum() / max(1, len(truth)))
    return {'macro_recall': float(np.mean(recall)), 'min_recall': min(recall), 'wrong_rate': wrong,
            'score': float(np.mean(recall)) + .2 * min(recall) - 3 * wrong, 'per_class': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--initialize', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=180)
    p.add_argument('--seed', type=int, default=79)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(4)
    d = np.load(a.data); labels = d['labels'].tolist()
    split = json.loads(a.split.read_text())
    assert split['labels'] == labels and labels[0] == 'other' and len(set(labels)) == len(labels)
    x, y, people, files = d['X'], d['y'], d['signers'], d['files']
    assert x.shape[1:] == (32, 153) and np.isfinite(x).all()
    held = set(split['held_signers']); calibration = set(split['calibration_signers'])
    train = np.flatnonzero(~np.isin(people, sorted(held)))
    valid = np.flatnonzero(np.isin(people, sorted(calibration)))
    test = np.flatnonzero(np.isin(people, sorted(held - calibration)))
    assert len(train) and len(valid) and len(test)
    assert not set(files[train]) & (set(files[valid]) | set(files[test]))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    xt = torch.from_numpy(x[train]).to(device); yt = torch.from_numpy(y[train]).long().to(device)
    xv = torch.from_numpy(x[valid]).to(device)
    model = FocusClassifier(angles=True, spatial=True, recent=True, num_classes=len(labels)).to(device)
    initializer = torch.load(a.initialize, map_location='cpu', weights_only=True)
    copied = initialize(model, initializer, labels)
    counts = torch.bincount(yt, minlength=len(labels))
    assert (counts > 0).all(), f'No training windows: {[labels[i] for i in range(len(labels)) if not counts[i]]}'
    pools = torch.cat([(yt == i).nonzero().flatten() for i in range(len(labels))])
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
    numbers = torch.tensor([labels.index(w) for w in FOCUS if w != 'sandwich'] + [labels.index('five'), labels.index('ten')], device=device)
    # Every application word gets the same baseline sampling opportunity.
    # Retain modest emphasis for confusable numbers and SANDWICH; the old
    # number-focused recipe would sample SANDWICH about 17 times as often as
    # HAMBURGER, which is inappropriate for the full ordering vocabulary.
    vocabulary_pool = torch.cat((torch.arange(1, len(labels), device=device), numbers,
                                 yt.new_full((2,), labels.index('sandwich'))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=1e-5)
    a.output.mkdir(parents=True, exist_ok=True); (a.output / 'checkpoints').mkdir(exist_ok=True)
    identity = {'data': hashlib.sha256(a.data.read_bytes()).hexdigest(), 'split': hashlib.sha256(a.split.read_bytes()).hexdigest(),
                'initializer': hashlib.sha256(a.initialize.read_bytes()).hexdigest(), 'epochs': a.epochs, 'seed': a.seed,
                'sources': {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in
                            [Path(__file__).resolve(), ROOT / 'ml/asl/train_focus.py']}}
    best, best_state, best_epoch, stale, history, start = -1e9, None, 0, 0, [], 1
    resume = a.output / 'resume.pt'
    if a.resume and resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        assert state['identity'] == identity, 'Changed source, data or recipe cannot resume'
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
        best, best_state, best_epoch, stale, history, start = state['best'], state['best_state'], state['best_epoch'], state['stale'], state['history'], state['epoch'] + 1
    def probability(tensor):
        model.eval()
        with torch.inference_mode(): return np.concatenate([model(v).softmax(-1).cpu().numpy() for v in tensor.split(256)])
    print(json.dumps({'device': str(device), 'train_windows': len(train), 'calibration_windows': len(valid), 'test_windows': len(test),
                      'labels': len(labels), 'initializer_parameters': len(copied), 'start_epoch': start}), flush=True)
    epoch = start - 1
    for epoch in (range(start, a.epochs + 1) if not (epoch >= 100 and stale >= 16) else []):
        model.train(); losses = []
        for _ in range(96):
            category = torch.cat((yt.new_zeros(32),
                                  vocabulary_pool[torch.randint(len(vocabulary_pool), (96,), device=device)]))
            chosen = pools[offsets[category] + (torch.rand(128, device=device) * counts[category]).long()]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(augment(xt[chosen], temporal=False)), yt[chosen], label_smoothing=.03)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1); optimizer.step(); losses.append(loss.item())
        scheduler.step()
        if epoch == 1 or epoch % 5 == 0:
            result = metrics(probability(xv), y[valid], labels)
            row = {'epoch': epoch, 'loss': float(np.mean(losses)), **result}; history.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'per_class'}), flush=True)
            current = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save({'state_dict': current, 'labels': labels, 'epoch': epoch}, a.output / 'checkpoints' / f'epoch-{epoch:03}.pt')
            if result['score'] > best: best, best_state, best_epoch, stale = result['score'], current, epoch, 0
            else: stale += 1
        tmp = resume.with_suffix('.pt.tmp')
        torch.save({'identity': identity, 'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                    'best': best, 'best_state': best_state, 'best_epoch': best_epoch, 'stale': stale, 'history': history}, tmp)
        tmp.replace(resume)
        if epoch >= 100 and stale >= 16: break
    model.load_state_dict(best_state)
    result = {'calibration': metrics(probability(xv), y[valid], labels),
              'test': metrics(probability(torch.from_numpy(x[test]).to(device)), y[test], labels)}
    model.cpu().eval()
    torch.save({'state_dict': model.state_dict(), 'labels': labels}, a.output / 'application_classifier.pt')
    path = a.output / 'application_classifier.onnx'
    torch.onnx.export(model, torch.randn(1, 32, 153), str(path), input_names=['landmarks'], output_names=['logits'],
                      dynamic_axes={'landmarks': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=18, dynamo=False)
    import onnxruntime as ort
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options)
    sample = np.random.default_rng(29).normal(size=(8, 32, 153)).astype(np.float32)
    with torch.inference_mode(): reference = model(torch.from_numpy(sample)).numpy()
    error = float(np.abs(reference - session.run(None, {'landmarks': sample})[0]).max())
    assert error < 1e-4
    manifest = {'labels': labels, 'model_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'identity': identity,
                'batch_composition': {'background': 32, 'weighted_words': 96,
                                      'word_weights': {'numbers': 2, 'sandwich': 3, 'other_words': 1}},
                'best_epoch': best_epoch, 'epochs_completed': epoch, 'history': history, **result,
                'onnx_max_error': error, 'split': split, 'threshold': .7, 'minimum_frames': 8,
                'caveat': 'Window diagnostics only. Full-video calibration and release gates are mandatory.'}
    (a.output / 'application_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'best_epoch': best_epoch, 'calibration': {k: v for k, v in result['calibration'].items() if k != 'per_class'},
                      'test': {k: v for k, v in result['test'].items() if k != 'per_class'}, 'onnx_max_error': error}), flush=True)


if __name__ == '__main__': main()
