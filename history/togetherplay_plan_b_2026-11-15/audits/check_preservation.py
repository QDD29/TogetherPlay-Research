import sys
sys.dont_write_bytecode=True
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];workspace=root.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
v2=workspace/'togetherplay_v2_2026-11-06'
manifest=json.loads((v2/'file_manifest.json').read_text(encoding='utf-8'))
files=manifest['files']
bad=[r['path'] for r in files if not (v2/r['path']).is_file() or sha(v2/r['path'])!=r['sha256']]
old=json.loads((v2/'results/original_archive.json').read_text(encoding='utf-8'))['files_manifest']
oldroot=workspace/'frontier_research_2026-11-06'
oldbad=[r['path'] for r in old if not (oldroot/r['path']).is_file() or sha(oldroot/r['path'])!=r['sha256']]
added=set(p.relative_to(oldroot).as_posix() for p in oldroot.rglob('*') if p.is_file())-{r['path'] for r in old}
result=dict(status='PASS' if not (bad or oldbad or added) else 'FAIL',v2_files_checked=len(files),original_files_checked=len(old),
            changed_v2=bad,changed_original=oldbad,added_original=sorted(added))
(root/'audits/original_preservation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False));assert result['status']=='PASS'
