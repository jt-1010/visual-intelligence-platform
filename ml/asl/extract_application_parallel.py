"""Run disjoint offline capture workers; publish completion only after all close."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--prefix', default='application')
    args = parser.parse_args()
    assert args.prefix.replace('-', '').isalnum()
    manifest = ROOT / f'docs/evaluation/{args.prefix}-citizen-manifest.json'
    rows = json.loads(manifest.read_text())
    assert len({r['file'] for r in rows}) == len(rows)
    processes, reports, handles = [], [], []
    try:
        for index in range(args.workers):
            subset = ROOT / f'data/{args.prefix}-worker-{index}-manifest.json'
            subset.write_text(json.dumps(rows[index::args.workers], indent=2) + '\n')
            report = ROOT / f'docs/evaluation/{args.prefix}-worker-{index}-extraction.json'; reports.append(report)
            handle = (ROOT / f'data/{args.prefix}-worker-{index}.log').open('w'); handles.append(handle)
            command = ['node', 'web/scripts/extract-browser-videos.mjs', '--source',
                       'D:/signorder-data/asl-citizen/ASL_Citizen/videos', '--clips', str(subset),
                       '--traces', 'data/evaluation/application-traces', '--output', str(report), '--resume', '--reuse-models']
            processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0))
        (ROOT / f'data/{args.prefix}-extraction-workers.json').write_text(json.dumps([p.pid for p in processes]))
        codes = [p.wait() for p in processes]
        results = [json.loads(path.read_text()) for path in reports]
        by_file = {row['file']: row for result in results for row in result['clips']}
        complete = (not any(codes) and all(r['finished'] for r in results) and set(by_file) == {r['file'] for r in rows})
        final = {'plannedClips': len(rows), 'finished': complete,
                 'method': results[0]['method'] + f' {args.workers} independent offline workers process disjoint recordings; inference waits rather than dropping frames. All workers closed before publishing completion.',
                 'caveat': results[0]['caveat'], 'workers': [str(p.relative_to(ROOT)) for p in reports],
                 'clips': [by_file[row['file']] for row in rows if row['file'] in by_file]}
        target = ROOT / f'docs/evaluation/{args.prefix}-balanced-extraction.json'
        temporary = target.with_suffix('.json.tmp'); temporary.write_text(json.dumps(final, indent=2) + '\n'); temporary.replace(target)
        assert complete, 'Capture workers failed or omitted a planned video; training remains blocked'
        print(json.dumps({'finished': True, 'clips': len(by_file)}), flush=True)
    finally:
        for handle in handles: handle.close()


if __name__ == '__main__': main()
