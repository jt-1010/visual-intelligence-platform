"""Turn complete UI video measurements into signer-disjoint training/evaluation traces."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def ui_trace(payload, clip):
    row = payload['result']
    assert row['complete'] and not row.get('error'), f'Incomplete UI test: {clip["file"]}'
    assert all(row['clip'][key] == clip[key] for key in ('id', 'file', 'label', 'signer', 'usage')), 'UI ground truth changed'
    frames = row.get('landmarks')
    assert frames and frames[0] == {'type': 'reset'}, 'UI coordinates/reset missing'
    previous = -1
    for frame in frames[1:]:
        assert len(frame['lm']) == 153 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in frame['lm']), 'Invalid tracked coordinates'
        assert math.isfinite(frame['timestampMs']) and frame['timestampMs'] > previous, 'Nonmonotonic UI capture'
        previous = frame['timestampMs']
    assert len(frames) > 1 and len(frames) - 1 == row['frames'] - row['droppedFrames'], 'UI capture count mismatch'
    return {'file': clip['file'], 'label': clip['label'], 'signer': clip['signer'],
        'unknown': False, 'landmarks': frames, 'source': 'real-time visible video lab',
        'model_identity_at_capture': payload['model']['model_identity']}


def merge_manifest(original, numbers, training, held):
    selected = {row['file']: dict(row) for row in original}
    assert len(selected) == len(original), 'Duplicate source manifest'
    known_numbers = {row['label'] for row in numbers}
    for clip in numbers:
        if (clip['signer'] not in held) != training:
            continue
        selected[clip['file']] = {'file': clip['file'], 'label': clip['label'], 'signer': clip['signer'],
            'split': clip['sourceSplit'], 'unknown': False}
    for row in selected.values():
        assert (row['signer'] not in held) == training, 'Signer leakage'
        if row['label'] in known_numbers:
            row['unknown'] = False
    return list(selected.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=ROOT / 'data/evaluation/number-video-catalog.json')
    parser.add_argument('--ui-traces', type=Path, default=ROOT / 'data/evaluation/number-ui-baseline')
    parser.add_argument('--train-traces', type=Path, default=ROOT / 'data/evaluation/browser-training')
    parser.add_argument('--evaluation-traces', type=Path, default=ROOT / 'data/evaluation/camera-release-video-clock')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/evaluation/number-lab-dataset')
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    numbers = catalog['clips']
    assert numbers and all(row['available'] for row in numbers), 'Missing planned number recordings'
    held = set(catalog['heldOutSigners'])
    index = json.loads((args.ui_traces / 'index.json').read_text())
    assert set(index['files']) == {row['id'] for row in numbers}, 'UI run did not plan every stored number'
    ui = {}
    for clip in numbers:
        payload = json.loads((args.ui_traces / (clip['id'] + '.json')).read_text())
        assert payload['model']['model_identity'] == index['modelIdentity'], 'Mixed model identities in UI run'
        ui[clip['file']] = ui_trace(payload, clip)
    counts = {}
    manifests = {}
    args.output.mkdir(parents=True, exist_ok=True)
    number_directory = args.output / 'numbers'
    number_directory.mkdir(exist_ok=True)
    for clip in ui.values():
        (number_directory / Path(clip['file']).with_suffix('.json').name).write_text(json.dumps(clip))
    (ROOT / 'docs/evaluation/number-all-manifest.json').write_text(json.dumps([
        {key: clip[key] for key in ('file', 'label', 'signer', 'unknown')} for clip in ui.values()], indent=2) + '\n')
    for partition, training, original, source in [
        ('train', True, 'browser-training-v2-manifest.json', args.train_traces),
        ('evaluation', False, 'browser-release-manifest.json', args.evaluation_traces),
    ]:
        rows = merge_manifest(json.loads((ROOT / 'docs/evaluation' / original).read_text()), numbers, training, held)
        directory = args.output / partition
        directory.mkdir(exist_ok=True)
        for row in rows:
            filename = Path(row['file']).with_suffix('.json').name
            target = directory / filename
            if row['file'] in ui:
                target.write_text(json.dumps({**ui[row['file']], **row}))
            else:
                old = json.loads((source / filename).read_text())
                assert all(old[key] == row[key] for key in ('file', 'label', 'signer')), 'Prior extraction mismatch'
                shutil.copy2(source / filename, target)
        path = ROOT / 'docs/evaluation' / f'number-{partition}-manifest.json'
        path.write_text(json.dumps(rows, indent=2) + '\n')
        manifests[partition] = rows
        counts[partition] = {'clips': len(rows), 'labels': dict(Counter(row['label'] for row in rows)),
            'manifest_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    assert not {row['signer'] for row in manifests['train']} & {row['signer'] for row in manifests['evaluation']}
    calibration = [row for row in manifests['evaluation'] if row['signer'] in catalog['calibrationSigners']]
    (ROOT / 'docs/evaluation/number-calibration-manifest.json').write_text(json.dumps(calibration, indent=2) + '\n')
    report = {'method': __doc__, 'ui_capture_identity': index, 'all_number_recordings': len(numbers),
        'missing_basics': catalog['missingBasics'], 'partitions': counts}
    (args.output / 'provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({name: {**count, 'labels': len(count['labels'])} for name, count in counts.items()}))


if __name__ == '__main__': main()
