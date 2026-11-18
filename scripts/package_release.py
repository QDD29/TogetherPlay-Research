#!/usr/bin/env python3
"""Create a complete hashed archive and three smaller independently useful parts."""
from pathlib import Path
import sys,json,hashlib,zipfile,argparse
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def selected_files():
    result=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():continue
        r=p.relative_to(ROOT)
        if any(part.startswith('.') or part=='__pycache__' for part in r.parts):continue
        if r.suffix=='.pyc' or str(r).startswith('audit/reruns/') or str(r).startswith('manifests/') or str(r).startswith('output/'):continue
        if str(r) in ['audit/execution_progress.json']:continue
        result.append(p)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT.parent/'deliverables');parser.add_argument('--manifest-only',action='store_true');args=parser.parse_args()
    files=selected_files();manifest={str(p.relative_to(ROOT)):digest(p) for p in files};(ROOT/'manifests').mkdir(exist_ok=True)
    (ROOT/'manifests/SHA256.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    (ROOT/'manifests/SHA256SUMS.txt').write_text(''.join(f'{h}  {name}\n' for name,h in manifest.items()))
    if args.manifest_only:print('Manifest files:',len(files));return
    args.out.mkdir(parents=True,exist_ok=True);files+=list((ROOT/'manifests').glob('*'))
    groups={'TogetherPlay_CPU_Rebuild_Complete.zip':files,
            'TogetherPlay_CPU_01_Code_Reports.zip':[p for p in files if p.relative_to(ROOT).parts[0] not in ['data','checkpoints','results']],
            'TogetherPlay_CPU_02_Data.zip':[p for p in files if p.relative_to(ROOT).parts[0]=='data'],
            'TogetherPlay_CPU_03_Models_Results.zip':[p for p in files if p.relative_to(ROOT).parts[0] in ['checkpoints','results']]}
    info=[]
    for name,paths in groups.items():
        dest=args.out/name
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for p in paths:z.write(p,Path('TogetherPlay-Research')/p.relative_to(ROOT))
        with zipfile.ZipFile(dest) as z:
            bad=z.testzip()
            if bad:raise ValueError('CRC failed: '+bad)
        info.append(dict(file=name,bytes=dest.stat().st_size,sha256=digest(dest),members=len(paths),crc_verified=True));print(info[-1],flush=True)
    (args.out/'SHA256SUMS.txt').write_text(''.join(f'{x["sha256"]}  {x["file"]}\n' for x in info))
    (args.out/'release_inventory.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':main()

# 打包实验文件
