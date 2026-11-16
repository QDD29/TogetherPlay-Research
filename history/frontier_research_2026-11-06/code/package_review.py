"""Manifest all local evidence and build a lightweight review archive.

Large caches, checkpoints and candidate predictions remain in the local study;
the review ZIP explicitly describes each omission and is not a runtime bundle.
"""
import hashlib
import json
import zipfile
from pathlib import Path

S=Path(__file__).resolve().parents[1]
OMIT_NAMES={'file_manifest.json','review_package_manifest.json'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def included(rel):
    parts=rel.parts
    if parts[0]=='cache':return False
    if parts[0]=='history':
        return rel.name in {'archive_note.json','protocol.json','runs.jsonl','benchmark.log'}
    if parts[0]=='results' and rel.suffix in {'.npz','.npy','.pt'}:return False
    return True
def main():
    files=sorted(p for p in S.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in OMIT_NAMES)
    manifest=[]
    for p in files:
        rel=p.relative_to(S)
        manifest.append(dict(path=rel.as_posix(),bytes=p.stat().st_size,sha256=sha(p),review_package=included(rel)))
    (S/'file_manifest.json').write_text(json.dumps(dict(scope='All study files except manifests themselves and bytecode caches; original datasets and runtimes are external dependencies.',files=manifest),ensure_ascii=False,indent=2),encoding='utf-8')
    note=dict(format='lightweight review archive',full_local_study=str(S),
        excluded='Large candidate caches, model weights, checkpoints, .npy/.npz embeddings and predictions, and historical per-run artifacts remain locally; per-file inclusion flags and hashes are in file_manifest.json.',
        reproducibility='Reviewable code, protocols, tabular outcomes, logs and self-contained demo; not a standalone training runtime or full-data distribution.',
        local_files=len(files),included_files=sum(r['review_package'] for r in manifest),
        local_bytes=sum(r['bytes'] for r in manifest),included_bytes=sum(r['bytes'] for r in manifest if r['review_package']))
    (S/'review_package_manifest.json').write_text(json.dumps(note,ensure_ascii=False,indent=2),encoding='utf-8')
    out=S.parent/'TogetherPlay_Frontier_Research_Review_2026-11-06.zip'
    assert not out.exists(),'Do not overwrite a delivered review package'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            if included(p.relative_to(S)):z.write(p,(Path(S.name)/p.relative_to(S)).as_posix())
        for name in sorted(OMIT_NAMES):z.write(S/name,f'{S.name}/{name}')
    with zipfile.ZipFile(out) as z:assert z.testzip() is None
    digest=sha(out)
    out.with_suffix('.zip.sha256').write_text(f'{digest}  {out.name}\n',encoding='ascii')
    print(json.dumps(dict(status='PASS',zip=str(out),zip_bytes=out.stat().st_size,sha256=digest,**note),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
