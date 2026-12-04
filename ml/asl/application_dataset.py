"""Plan and prepare all application words, preserving recording and signer splits."""
import argparse
import json
from pathlib import Path
from stream_dataset import ROOT, LABELS, CALIBRATION_SIGNERS, prepare


def plan(prefix='application'):
    catalog = json.loads((ROOT / 'data/evaluation/sign-video-catalog.json').read_text())
    extra = [row for row in catalog['clips'] if row.get('source') == 'wlasl']
    # Reserve a CHICKEN signer as a test case: the available download has no
    # original test example. A person is held out across ALL downloaded classes.
    calibration = {row['signer'] for row in extra if row['usage'] == 'calibration'}
    test = {row['signer'] for row in extra if row['usage'] == 'test'}
    assert not calibration & test
    held = set(catalog['heldOutSigners']) | calibration | test
    calibration |= CALIBRATION_SIGNERS
    external = [{'file': row['file'], 'label': row['label'], 'signer': row['signer'],
                 'split': row['sourceSplit'], 'source': 'wlasl', 'unknown': False,
                 'forceTranscode': row.get('forceTranscode', False)} for row in extra]
    citizen = json.loads((ROOT / f'docs/evaluation/{prefix}-citizen-manifest.json').read_text())
    all_rows = citizen + external
    assert len({row['file'] for row in all_rows}) == len(all_rows)
    words = set(json.loads((ROOT / f'docs/evaluation/{prefix}-vocabulary.json').read_text())) | {r['label'] for r in external}
    labels = LABELS + sorted(words - set(LABELS))
    for name, rows in [('external', external), ('combined-train', [r for r in all_rows if r['signer'] not in held]),
                       ('combined-evaluation', [r for r in all_rows if r['signer'] in held]),
                       ('combined-calibration', [r for r in all_rows if r['signer'] in calibration])]:
        (ROOT / f'docs/evaluation/{prefix}-{name}-manifest.json').write_text(json.dumps(rows, indent=2) + '\n')
    split = {'labels': labels, 'held_signers': sorted(held), 'calibration_signers': sorted(calibration),
             'test_signers': sorted(held - calibration),
             'caveat': 'WLASL identities are disjoint within WLASL. Cross-dataset human identity and legacy pretraining exclusions are unverified.'}
    (ROOT / f'docs/evaluation/{prefix}-split.json').write_text(json.dumps(split, indent=2) + '\n')
    print(json.dumps({'classes_with_background': len(labels), 'external_clips': len(external), 'split': split}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan', 'prepare'])
    parser.add_argument('--prefix', default='application')
    args = parser.parse_args()
    assert args.prefix.replace('-', '').isalnum()
    if args.command == 'plan': plan(args.prefix)
    else:
        split = json.loads((ROOT / f'docs/evaluation/{args.prefix}-split.json').read_text())
        directory = ROOT / 'data/evaluation/application-traces'
        prepare(directory, directory, ROOT / f'data/evaluation/{args.prefix}-dataset/windows.npz',
                ROOT / f'docs/evaluation/{args.prefix}-combined-train-manifest.json',
                ROOT / f'docs/evaluation/{args.prefix}-combined-evaluation-manifest.json',
                labels=split['labels'], held_signers=split['held_signers'])
