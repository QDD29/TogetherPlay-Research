from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

SEED = 17

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]

def write_text(path, text, frozen=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if frozen and path.exists():
        if path.read_text(encoding='utf-8') != text:
            raise FileExistsError(f'Refusing to overwrite frozen artifact: {path}')
        return
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8', newline='\n')
    os.replace(temporary, path)

def write_json(path, value, frozen=False):
    # SQLite canonical JSON can reorder nested keys on replay; compare JSON values,
    # not pretty-print insertion order, while retaining the original file bytes.
    if frozen and Path(path).exists():
        if canonical(read_json(path)) != canonical(value):
            raise FileExistsError(f'Refusing to overwrite frozen artifact: {path}')
        return
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', frozen)

def write_jsonl(path, rows, frozen=False):
    write_text(path, ''.join(canonical(row) + '\n' for row in rows), frozen)

def archive_source_manifest(project):
    project = Path(project)
    source = project.parent / 'togetherplay_plan_b_2026-11-15'
    record = project / 'audits' / 'original_readonly_manifest.json'
    if record.exists():
        return read_json(record)
    files = [p for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and p.suffix not in {'.pyc', '.tmp'}]
    manifest = {'source': str(source), 'files': {str(p.relative_to(source)): file_hash(p) for p in sorted(files)}}
    archive = project.parent / 'TogetherPlay_PlanB_2026-11-15.zip'
    manifest['preexisting_archive'] = {'path': str(archive), 'exists': archive.exists(),
                                     'sha256': file_hash(archive) if archive.exists() else None}
    write_json(record, manifest, frozen=True)
    return manifest

def verify_original(project):
    manifest = read_json(Path(project) / 'audits' / 'original_readonly_manifest.json')
    source = Path(manifest['source'])
    bad = [name for name, sha in manifest['files'].items()
           if not (source / name).exists() or file_hash(source / name) != sha]
    if bad:
        raise RuntimeError(f'Original changed: {bad}')
    archive=manifest.get('preexisting_archive',{})
    if archive.get('exists') and file_hash(archive['path'])!=archive['sha256']:
        raise RuntimeError('Original archive changed')
    return {'verified_files': len(manifest['files']), 'unchanged': True,'original_archive_unchanged':bool(archive.get('exists'))}
