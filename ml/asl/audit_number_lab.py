"""Explain accepted-word failures and original/specialist disagreements in UI captures."""
import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def inspect(payload):
    row = payload['result']
    contradictions = []
    for detail in row['diagnostics']:
        base, context, shape = (detail['heads'].get(name) for name in ('original', 'context', 'handshape'))
        if not all((base, context, shape)):
            continue
        eligible = (detail['windowFrames'] >= 32 or base['label'] in {'one', 'two', 'three', 'four', 'six', 'seven', 'eight', 'nine', 'sandwich'})
        if (eligible and base['confidence'] >= .4 and base['margin'] >= .2
            and context['label'] == shape['label'] != base['label'] and context['label'] != 'other'
            and all(head['confidence'] >= .6 and head['margin'] >= .2 for head in (context, shape))):
            contradictions.append({'videoMs': detail.get('videoMs'), 'original': base, 'context': context, 'handshape': shape,
                'decision': detail['prediction']})
    return {'file': row['clip']['file'], 'label': row['clip']['label'], 'signer': row['clip']['signer'],
        'usage': row['clip']['usage'], 'events': row['events'], 'frames': row['frames'], 'handFrames': row['handFrames'],
        'complete': row['complete'], 'error': row.get('error'), 'supported': row['supported'],
        'exact': row['events'] == [row['clip']['label']], 'contradictions': contradictions}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=ROOT / 'data/evaluation/number-ui-baseline')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/evaluation/number-ui-baseline-audit.json')
    args = parser.parse_args()
    index = json.loads((args.traces / 'index.json').read_text())
    rows = [inspect(json.loads(path.read_text())) for identity in index['files']
        if (path := args.traces / (identity + '.json')).is_file()]
    report = {'modelIdentity': index['modelIdentity'], 'processed': len(rows), 'planned': len(index['files']),
        'complete': len(rows) == len(index['files']) and all(row['complete'] and not row['error'] for row in rows),
        'wrong_pairs': dict(Counter(f'{row["label"]}->{event}' for row in rows for event in row['events'] if event != row['label'])),
        'contradiction_clips': sum(bool(row['contradictions']) for row in rows), 'clips': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'clips'}))
