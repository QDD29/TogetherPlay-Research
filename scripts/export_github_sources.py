#!/usr/bin/env python3
"""Prepare bounded UTF-8 Git-tree payloads; data/weights remain release artifacts.

This script does not authenticate or transmit anything. The caller submits the
prepared records through the authorized GitHub connector and verifies readback.
"""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    permitted = {'.py', '.md', '.txt', '.csv', '.json'}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part.startswith('.') or part == '__pycache__' for part in rel.parts):
            continue
        if rel.parts[0] in {'data', 'checkpoints', 'assets', 'output', 'manifests'}:
            continue
        if str(rel).startswith(('audit/reruns/', 'audit/pdf_render/',
                                'results/performance/requests/',
                                'results/constant_guard_performance/requests/')):
            continue
        if path.suffix not in permitted or path.stat().st_size > 250_000:
            continue
        if str(rel) in {'audit/execution_progress.json', 'audit/github_delivery.json',
                        'audit/github_remote_readback.json', 'audit/acceptance_report_status.json'}:
            continue
        try:
            content = path.read_bytes().decode('utf-8')
        except UnicodeDecodeError:
            continue
        records.append({'path': str(rel), 'mode': '100644', 'type': 'blob', 'content': content})
    chunks, current, size = [], [], 0
    for item in records:
        item_size = len(json.dumps(item, ensure_ascii=False).encode())
        # A single large source file can exceed this target; it stays intact.
        if current and size + item_size > 60_000:
            chunks.append(current); current = []; size = 0
        current.append(item); size += item_size
    if current:
        chunks.append(current)
    for index, items in enumerate(chunks):
        (args.out / f'chunk_{index:03d}.json').write_text(json.dumps(items, ensure_ascii=False))
    manifest = {r['path']: {'sha256': hashlib.sha256(r['content'].encode()).hexdigest(),
                           'bytes': len(r['content'].encode())} for r in records}
    summary = {'files': len(records), 'bytes': sum(r['bytes'] for r in manifest.values()),
               'chunks': len(chunks), 'paths': manifest,
               'scope': 'Only selected small UTF-8 source/config/report/audit/summary files; no full data or model backup.'}
    (args.out / 'source_manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: summary[k] for k in ['files', 'bytes', 'chunks', 'scope']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

# 导出要上传到 GitHub 的源码
