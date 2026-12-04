"""Index stored number recordings using dataset labels and signer-disjoint usage."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
NUMBERS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(), range(21)))
NUMBERS.update(thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90, hundred=100, thousand=1000, million=1000000, billion=1000000000)
CALIBRATION = {'P7', 'P14', 'P30', 'P36', 'P10', 'P11', 'P20', 'P21'}


def build_catalog(source, held):
    clips = []
    for split in sorted((source / 'splits').glob('*.csv')):
        with split.open(encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                label = re.sub(r'[ _]?\d+$', '', row['Gloss']).strip().lower()
                if label not in NUMBERS:
                    continue
                filename, signer = row['Video file'], row['Participant ID']
                if Path(filename).name != filename or '\\' in filename:
                    raise ValueError('Expected a video basename')
                clips.append({'id': hashlib.sha256(filename.encode()).hexdigest()[:20],
                    'file': filename, 'label': label, 'value': NUMBERS[label], 'signer': signer,
                    'usage': 'training' if signer not in held else 'calibration' if signer in CALIBRATION else 'test',
                    'sourceSplit': split.stem, 'available': (source / 'videos' / filename).is_file()})
    assert clips and len({clip['file'] for clip in clips}) == len(clips), 'Empty/duplicate number catalog'
    clips.sort(key=lambda clip: (clip['value'], clip['signer'], clip['file']))
    labels = {clip['label'] for clip in clips if clip['available']}
    return {'version': 1, 'sourceDirectory': str((source / 'videos').resolve()), 'clips': clips,
        'missingBasics': [label for label, number in NUMBERS.items() if number <= 10 and label not in labels],
        'heldOutSigners': sorted(held), 'calibrationSigners': sorted(CALIBRATION)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/evaluation/number-video-catalog.json')
    args = parser.parse_args()
    held = set(json.loads((ROOT / 'docs/evaluation/model-baseline.json').read_text())['validation_signers'])
    catalog = build_catalog(args.source, held)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(catalog, indent=2) + '\n')
    print(json.dumps({'clips': len(catalog['clips']), 'available': sum(clip['available'] for clip in catalog['clips']),
        'labels': sorted({clip['label'] for clip in catalog['clips']}), 'missingBasics': catalog['missingBasics']}))
