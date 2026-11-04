"""Create and checksum the completed self-contained research bundle (no fonts)."""
from pathlib import Path
import zipfile, hashlib, json, time
ROOT=Path(__file__).resolve().parents[1]
assert (ROOT/'results/all_computation_complete.json').exists(), 'Experiments still incomplete'
assert (ROOT/'REPORT_zh.md').exists()
assert (ROOT/'figures/cold_backbone_comparison.png').exists()
archive=ROOT.parent/'Steam_Backbone_Comparison_2026-10-27.zip'
allowed_dirs={'src','data','results','provenance','figures'}
allowed_files={'REPORT_zh.md','README_zh.md','protocol.json','protocol_mixed_diagnostic.json','requirements.txt','LICENSE_GPL3.txt'}
files=[]
for f in ROOT.rglob('*'):
 if not f.is_file():continue
 rel=f.relative_to(ROOT)
 if rel.parts[0] not in allowed_dirs and str(rel) not in allowed_files:continue
 if '__pycache__' in rel.parts or f.suffix.lower() in {'.pyc','.ttf','.otf','.ttc','.woff','.woff2','.pid'}:continue
 files.append(f)
manifest={str(f.relative_to(ROOT)):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(files)}
(ROOT/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
files.append(ROOT/'MANIFEST.json')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for f in sorted(files):z.write(f,'steam_backbone_comparison/'+str(f.relative_to(ROOT)))
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for rel,m in manifest.items():
  b=z.read('steam_backbone_comparison/'+rel)
  assert len(b)==m['bytes'] and hashlib.sha256(b).hexdigest()==m['sha256']
record={'archive':archive.name,'files':len(files),'bytes':archive.stat().st_size,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'all_member_hashes_match':True,'zip_crc_passed':True,'font_files_included':False,'time':time.time()}
(ROOT.parent/'Steam_Backbone_Comparison_integrity.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2),flush=True)
