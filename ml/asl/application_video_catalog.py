"""Index application vocabulary, real video provenance and explicit coverage gaps."""
import csv
import hashlib
import json
from pathlib import Path
import re

from number_video_catalog import NUMBERS, CALIBRATION, ROOT

FOOD = set('hamburger chicken nuggets bacon cheese lettuce onion pickle tomato potato tea orange apple chocolate cake pie cream meat pepper coffee milk juice water drink bread sandwich salad fish frenchfries fry icecream cookie hotdog pizza soda pop shake sauce salt spicy sweet egg breakfast lunch dinner cold hot'.split())
ADDITIONAL = FOOD | {'remove', 'without', 'instead'}


def main():
    original = json.loads((ROOT / 'data/evaluation/number-video-catalog.json').read_text())
    directory = Path(original['sourceDirectory'])
    wanted = set(json.loads((ROOT / 'ml/asl/artifacts/labels.json').read_text())) | ADDITIONAL | set(NUMBERS)
    held = set(original['heldOutSigners'])
    clips = []
    for split in sorted((directory.parent / 'splits').glob('*.csv')):
        for row in csv.DictReader(split.open(encoding='utf-8-sig')):
            label = re.sub(r'[ _]?\d+$', '', row['Gloss']).strip().lower()
            if label not in wanted: continue
            filename, signer = row['Video file'], row['Participant ID']
            assert Path(filename).name == filename and '\\' not in filename
            clips.append({'id': hashlib.sha256(filename.encode()).hexdigest()[:20], 'file': filename,
                'label': label, 'value': NUMBERS.get(label), 'kind': 'number' if label in NUMBERS else 'food' if label in FOOD else 'conversation',
                'source': 'citizen', 'signer': signer, 'sourceSplit': split.stem,
                'usage': 'training' if signer not in held else 'calibration' if signer in CALIBRATION else 'test',
                'available': (directory / filename).is_file()})
    extra_path = ROOT / 'data/evaluation/wlasl-downloads.json'
    if extra_path.exists():
        external = [row for row in json.loads(extra_path.read_text()) if row.get('valid_video')]
        calibration = {row['signer_id'] for row in external if row['split'] == 'val'}
        test = {row['signer_id'] for row in external if row['split'] == 'test'} | {38}
        assert not calibration & test, 'External signer split overlap'
        for row in external:
            filename = row['video_id'] + '.mp4'
            clips.append({'id': hashlib.sha256(('wlasl/' + filename).encode()).hexdigest()[:20],
                'file': filename, 'label': row['label'], 'value': NUMBERS.get(row['label']), 'forceTranscode': row.get('browser_transcode', False),
                'kind': 'number' if row['label'] in NUMBERS else 'food', 'source': 'wlasl',
                'signer': f'WLASL-{row["signer_id"]}', 'sourceSplit': row['split'],
                'usage': 'test' if row['signer_id'] in test else 'calibration' if row['signer_id'] in calibration else 'training', 'available': True})
    assert clips and len({clip['id'] for clip in clips}) == len(clips)
    clips.sort(key=lambda clip: (clip['kind'], clip['label'], clip['signer'], clip['file']))
    present = {clip['label'] for clip in clips if clip['available']}
    missing = sorted((wanted - set(NUMBERS)) - present)
    catalog = {**original, 'sourceDirectories': {'citizen': str(directory), 'wlasl': str(ROOT / 'data/evaluation/wlasl-videos')},
        'clips': clips, 'missingSigns': missing, 'missingBasics': [name for name, value in NUMBERS.items() if value <= 10 and name not in present],
        'wordLabels': sorted(present | set(missing))}
    (ROOT / 'data/evaluation/sign-video-catalog.json').write_text(json.dumps(catalog, indent=2) + '\n')
    print(json.dumps({'videos': len(clips), 'signs': len(present), 'missing': missing}))


if __name__ == '__main__': main()
