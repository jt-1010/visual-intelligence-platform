"""Resume the local application experiment without ever replacing production artifacts."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait-for-extraction', action='store_true')
    p.add_argument('--full', action='store_true', help='Use all stored training people plus broader background controls')
    a = p.parse_args()
    prefix = 'application-full' if a.full else 'application'
    artifact = 'data/evaluation/application-v2' if a.full else 'data/evaluation/application-v1'
    report = ROOT / f'docs/evaluation/{prefix}-balanced-extraction.json'
    status = ROOT / 'data/application-pipeline-status.json'
    def step(name, command):
        status.write_text(json.dumps({'step': name, 'running': True, 'command': command}, indent=2) + '\n')
        print(json.dumps({'starting': name}), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        print(json.dumps({'completed': name}), flush=True)
    try:
        if a.full:
            step('Full manifests', [sys.executable, 'ml/asl/application_manifests.py', '--full', '--prefix', prefix])
            step('Full splits', [sys.executable, 'ml/asl/application_dataset.py', 'plan', '--prefix', prefix])
        if a.wait_for_extraction:
            status.write_text('{"step":"waiting for complete Citizen extraction","running":true}\n')
            while True:
                try:
                    if json.loads(report.read_text()).get('finished'): break
                except (OSError, json.JSONDecodeError):
                    # An older extractor writes its progress report in place.
                    # Wait for the next complete read rather than losing a run.
                    pass
                time.sleep(10)
        else:
            step('Citizen extraction', [sys.executable, 'ml/asl/extract_application_parallel.py', '--workers', '4', '--prefix', prefix])
        extraction = json.loads(report.read_text())
        assert extraction['finished'] and len(extraction['clips']) == extraction['plannedClips'] and all(c['completed'] for c in extraction['clips'])
        step('External extraction', ['node', 'web/scripts/extract-browser-videos.mjs', '--source', 'data/evaluation/wlasl-videos',
            '--clips', f'docs/evaluation/{prefix}-external-manifest.json', '--traces', 'data/evaluation/application-traces',
            '--output', f'docs/evaluation/{prefix}-external-extraction.json', '--resume', '--reuse-models'])
        step('Dataset', [sys.executable, 'ml/asl/application_dataset.py', 'prepare', '--prefix', prefix])
        step('Baseline', [sys.executable, 'ml/asl/replay_application.py', '--manifest', f'docs/evaluation/{prefix}-combined-evaluation-manifest.json',
            '--focus', 'ml/asl/artifacts/focus', '--output', f'docs/evaluation/{prefix}-baseline.json'])
        step('Training', [sys.executable, 'ml/asl/train_application.py', '--data', f'data/evaluation/{prefix}-dataset/windows.npz',
            '--split', f'docs/evaluation/{prefix}-split.json', '--initialize',
            'data/evaluation/application-v1/application_classifier.pt' if a.full else 'data/evaluation/number-context-v1/checkpoints/epoch-070.pt',
            '--output', artifact, '--resume'])
        step('Calibration', [sys.executable, 'ml/asl/replay_application.py', '--manifest', f'docs/evaluation/{prefix}-combined-calibration-manifest.json',
            '--application', artifact, '--calibrate', '--output', f'docs/evaluation/{prefix}-calibration.json'])
        step('Held out replay', [sys.executable, 'ml/asl/replay_application.py', '--manifest', f'docs/evaluation/{prefix}-combined-evaluation-manifest.json',
            '--application', artifact, '--output', f'docs/evaluation/{prefix}-replay.json'])
        status.write_text('{"step":"finished experiment; fresh real-time verification required before promotion","running":false,"finished":true}\n')
    except Exception as error:
        previous = json.loads(status.read_text()) if status.exists() else {}
        status.write_text(json.dumps({**previous, 'running': False, 'finished': False, 'error': str(error)}, indent=2) + '\n')
        raise


if __name__ == '__main__': main()
