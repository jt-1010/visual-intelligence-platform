"""Choose one test person per recorded word before seeing candidate results."""
import hashlib
import json
from stream_dataset import ROOT

catalog = json.loads((ROOT / 'data/evaluation/sign-video-catalog.json').read_text())
selected = []
for word in sorted({row['label'] for row in catalog['clips'] if row['available']}):
    pool = [row for row in catalog['clips'] if row['label'] == word and row['available'] and row['usage'] == 'test']
    assert pool, f'No independent test recording for {word}'
    pool.sort(key=lambda row: hashlib.sha256(('application-live-61/' + row['file']).encode()).hexdigest())
    selected.append({key: pool[0][key] for key in ['file', 'label', 'signer', 'source', 'usage']})
path = ROOT / 'docs/evaluation/application-live-manifest.json'
path.write_text(json.dumps(selected, indent=2) + '\n')
print(json.dumps({'planned': len(selected), 'people': len({row['signer'] for row in selected}),
                  'selection': 'Deterministic seed 61, one test recording per available word, chosen before candidate results.'}))
