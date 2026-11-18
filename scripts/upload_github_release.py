#!/usr/bin/env python3
"""Optional GitHub CLI release upload plus mandatory download/SHA256 check.

Not executed in the hosted task: its connector has no Releases upload operation
and its browser is not authenticated to the private repository. Run this only
with an already authenticated local `gh` CLI. It never overwrites a release.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'QDD29/TogetherPlay-Research'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def command(*args):
    return subprocess.run(['gh', *args], check=True, text=True, capture_output=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir', type=Path, required=True,
                        help='Directory containing the four ZIPs, release_inventory.json, and SHA256SUMS.txt')
    parser.add_argument('--tag', default='cpu-rebuild-2026-11-04-artifacts')
    parser.add_argument('--commit', required=True, help='Verified source commit SHA from audit/github_delivery.json')
    args = parser.parse_args()
    if not shutil.which('gh'):
        raise SystemExit('GitHub CLI gh is not installed; no upload was attempted.')
    if command('api', f'repos/{REPOSITORY}', '--jq', '.private') != 'true':
        raise SystemExit('Expected the user-authorized private repository; no upload was attempted.')
    existing = subprocess.run(['gh', 'release', 'view', args.tag, '--repo', REPOSITORY],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if existing.returncode == 0:
        raise SystemExit('This tag already has a release. Refusing to overwrite it.')
    folder = args.archive_dir.resolve()
    inventory = json.loads((folder / 'release_inventory.json').read_text())
    names = [row['file'] for row in inventory]
    if len(names) != 4 or len(set(names)) != 4:
        raise SystemExit('Expected exactly the four recorded delivery archives.')
    for row in inventory:
        path = folder / row['file']
        if path.parent != folder or digest(path) != row['sha256']:
            raise SystemExit('Local archive path or SHA256 failed: ' + row['file'])
    assets = [folder / name for name in names] + [folder / 'SHA256SUMS.txt', folder / 'release_inventory.json']
    with tempfile.TemporaryDirectory(prefix='togetherplay-release-') as temporary:
        temporary = Path(temporary)
        notes = temporary / 'notes.md'
        notes.write_text('''# CPU reconstruction and evidence archive

Includes the immutable V1 experiment, one explicitly post-test constant-feature
guard supplement, full selected data, fitted checkpoints, predictions, Chinese
reports and audit scripts. Historical frontier artifacts were not recovered.
See ACCEPTANCE_REPORT_zh for PASS/PARTIAL scope and all negative results.

Use either the complete ZIP or all three partition ZIPs. SHA256SUMS.txt covers
all four archives; the internal manifests cover individual project files.
''')
        url = command('release', 'create', args.tag, *map(str, assets), '--repo', REPOSITORY,
                      '--target', args.commit, '--title', 'TogetherPlay CPU reconstruction 2026-11-04',
                      '--notes-file', str(notes))
        downloaded = temporary / 'downloaded'; downloaded.mkdir()
        arguments = ['release', 'download', args.tag, '--repo', REPOSITORY, '--dir', str(downloaded)]
        for name in names:
            arguments.extend(['--pattern', name])
        command(*arguments)
        checks = [{'file': row['file'], 'sha256': digest(downloaded / row['file']),
                   'expected_sha256': row['sha256']} for row in inventory]
        passed = all(row['sha256'] == row['expected_sha256'] for row in checks)
        receipt = {'status': 'PASS' if passed else 'FAIL', 'repository': REPOSITORY,
                   'tag': args.tag, 'requested_commit': args.commit, 'release_url': url,
                   'tag_commit_independently_read_back': False,
                   'scope': 'Four archive upload/download byte checks; the requested commit is not a separately verified tag target.',
                   'actual_upload_and_download_performed': True, 'checks': checks}
        output = ROOT / 'audit/reruns/github_release_roundtrip.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        if not passed:
            raise SystemExit('Downloaded release archive checksum mismatch; inspect the saved receipt.')


if __name__ == '__main__':
    main()

# 上传实验压缩包到 GitHub
