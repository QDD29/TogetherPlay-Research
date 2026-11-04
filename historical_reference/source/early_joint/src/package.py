from pathlib import Path
import json,zipfile,hashlib,sys,os,platform
ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/mnt/data/Steam_Joint_Coordination_Research_2026-10-31.zip')
def files():
 return [p for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['manifest.sha256','games.parquet','game_tags.parquet']]
def build():
 paths=files();manifest='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(ROOT)) for p in paths)+'\n';(ROOT/'manifest.sha256').write_text(manifest)
 with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in paths+[ROOT/'manifest.sha256']:z.write(p,arcname=str(Path('steam_joint_coordination')/p.relative_to(ROOT)))
 with zipfile.ZipFile(OUT) as z:assert z.testzip() is None
 print(json.dumps({'path':str(OUT),'bytes':OUT.stat().st_size,'MiB':OUT.stat().st_size/2**20,'file_count':len(paths)+1,'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest()}))
if __name__=='__main__':build()
