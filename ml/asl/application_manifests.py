"""Reuse verified captures and require complete, signer-disjoint application video extraction."""
import csv
import json
from pathlib import Path
import re
import shutil
import random
import argparse

from application_video_catalog import ADDITIONAL
from number_video_catalog import NUMBERS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--prefix', default='application')
    args = parser.parse_args()
    assert args.prefix.replace('-', '').isalnum()
    catalog = json.loads((ROOT / 'data/evaluation/sign-video-catalog.json').read_text())
    held = set(catalog['heldOutSigners'])
    wanted = set(json.loads((ROOT / 'ml/asl/artifacts/labels.json').read_text())) | ADDITIONAL | set(NUMBERS)
    selected = {}
    for clip in catalog['clips']:
        if clip.get('source') == 'citizen' and clip['available']:
            selected[clip['file']] = {'file': clip['file'], 'label': clip['label'], 'signer': clip['signer'],
                'split': clip['sourceSplit'], 'unknown': False}
    for path in ['docs/evaluation/number-train-manifest.json', 'docs/evaluation/number-evaluation-manifest.json']:
        for row in json.loads((ROOT / path).read_text()): selected.setdefault(row['file'], row)
    directory = Path(catalog['sourceDirectory'])
    for split in sorted((directory.parent / 'splits').glob('*.csv')):
        for row in csv.DictReader(split.open(encoding='utf-8-sig')):
            label = re.sub(r'[ _]?\d+$', '', row['Gloss']).strip().lower()
            if label not in {'visit', 'bird', 'book', 'meet', 'name'}: continue
            if not (directory / row['Video file']).is_file(): continue
            selected[row['Video file']] = {'file': row['Video file'], 'label': label, 'signer': row['Participant ID'],
                'split': split.stem, 'unknown': True}
    # Preserve every existing capture and all number/SANDWICH recordings. New
    # training examples cover up to twelve distinct people per remaining word.
    existing = set()
    for name in ['number-train-manifest.json', 'number-evaluation-manifest.json']:
        existing.update(row['file'] for row in json.loads((ROOT / 'docs/evaluation' / name).read_text()))
    keep = [row for row in selected.values() if row['file'] in existing or row['signer'] in held
        or row['label'] in set(NUMBERS) | {'sandwich'} or row['unknown']]
    rng = random.Random(515)
    for label in sorted(wanted - set(NUMBERS) - {'sandwich'}):
        covered = {row['signer'] for row in keep if row['label'] == label and row['signer'] not in held}
        pool = [row for row in selected.values() if row['label'] == label and row['signer'] not in held and row['file'] not in existing]
        rng.shuffle(pool)
        for row in pool:
            if len(covered) >= 12: break
            if row['signer'] not in covered: keep.append(row); covered.add(row['signer'])
    if args.full:
        keep = list(selected.values())
        # Broader background variation, with a known confusable and common
        # non-order gestures included explicitly. Only training people enter.
        background = {}
        for split in sorted((directory.parent / 'splits').glob('*.csv')):
            for row in csv.DictReader(split.open(encoding='utf-8-sig')):
                label = re.sub(r'[ _]?\d+$', '', row['Gloss']).strip().lower()
                if label in wanted or row['Participant ID'] in held: continue
                if not (directory / row['Video file']).is_file(): continue
                background.setdefault(label, []).append({'file': row['Video file'], 'label': label,
                    'signer': row['Participant ID'], 'split': split.stem, 'unknown': True})
        names = sorted(background); rng.shuffle(names)
        names = sorted(set(names[:256]) | ({'yellow', 'hello', 'bye'} & set(background)))
        for name in names:
            pool = background[name]; rng.shuffle(pool); keep.append(pool[0])
    rows = list({row['file']: row for row in keep}.values())
    target = ROOT / 'data/evaluation/application-traces'
    target.mkdir(exist_ok=True)
    reused = 0
    for row in rows:
        filename = Path(row['file']).with_suffix('.json').name
        for previous in ['number-lab-dataset/train', 'number-lab-dataset/evaluation']:
            source = ROOT / 'data/evaluation' / previous / filename
            if source.is_file():
                recorded = json.loads(source.read_text())
                assert all(recorded[key] == row[key] for key in ('file', 'label', 'signer'))
                if not (target / filename).exists(): shutil.copy2(source, target / filename)
                reused += 1
                break
    for name, group in [('citizen', rows), ('train', [r for r in rows if r['signer'] not in held]),
        ('evaluation', [r for r in rows if r['signer'] in held]),
        ('calibration', [r for r in rows if r['signer'] in catalog['calibrationSigners']])]:
        (ROOT / 'docs/evaluation' / f'{args.prefix}-{name}-manifest.json').write_text(json.dumps(group, indent=2) + '\n')
    trained_labels = sorted({row['label'] for row in rows if row['label'] in wanted})
    (ROOT / f'docs/evaluation/{args.prefix}-vocabulary.json').write_text(json.dumps(trained_labels, indent=2) + '\n')
    print(json.dumps({'planned': len(rows), 'reused': reused, 'new_captures': len(rows) - reused,
        'application_labels': len(trained_labels), 'held_out': sum(row['signer'] in held for row in rows)}))


if __name__ == '__main__': main()
