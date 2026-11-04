#!/usr/bin/env python3
"""Public entry point. All defaults use CPU and packaged relative paths."""
from pathlib import Path
import sys,json,argparse,subprocess,shutil,zipfile,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description='TogetherPlay CPU research pipeline')
    p.add_argument('command',choices=['prepare','backbone','train','evaluate','verify','replay','refit','demo','restore','full','integrity','test','benchmark'])
    p.add_argument('--source',type=Path,help='Extracted dense_friends_dataset folder for prepare')
    p.add_argument('--config',type=Path,default=ROOT/'configs/cpu_rebuild.json')
    p.add_argument('--dest',type=Path)
    p.add_argument('--family',default='coordination');p.add_argument('--regime',default='B',choices=['A','B']);p.add_argument('--market',type=int,default=0)
    p.add_argument('--checkpoint',type=Path)
    args,extra=p.parse_known_args()
    from togetherplay.common import read_json,seed_everything
    cfg=read_json(args.config);seed_everything(cfg['seed'],cfg['threads'])
    if args.command=='prepare':
        from togetherplay.data import prepare_data
        if not args.source:p.error('prepare requires --source pointing to extracted dense_friends_dataset')
        prepare_data(args.source)
    elif args.command=='backbone':
        from togetherplay.backbone import train_backbone
        train_backbone(cfg)
    elif args.command=='train':
        from togetherplay.experiment import run_training
        run_training(cfg)
    elif args.command=='evaluate':
        from togetherplay.experiment import run_evaluation
        run_evaluation(cfg)
    elif args.command=='test':
        subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],cwd=ROOT,check=True)
    elif args.command in ['verify','replay','refit','benchmark']:
        name={'verify':'verify_new_run.py','replay':'replay_new_models.py','refit':'refit_frozen.py','benchmark':'benchmark_inference.py'}[args.command]
        command=[sys.executable,str(ROOT/'scripts'/name)]
        if args.command=='benchmark' and args.checkpoint:command+=['--checkpoint',str(args.checkpoint)]
        subprocess.run(command+extra,cwd=ROOT,check=True)
    elif args.command=='integrity':
        manifest=read_json(ROOT/'manifests/SHA256.json');bad=[]
        for rel,expected in manifest.items():
            path=ROOT/rel
            if not path.is_file():bad.append(rel+':missing');continue
            h=hashlib.sha256()
            with path.open('rb') as f:
                for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
            if h.hexdigest()!=expected:bad.append(rel+':hash')
        print(json.dumps({'files':len(manifest),'passed':not bad,'failures':bad},ensure_ascii=False,indent=2))
        if bad:sys.exit(1)
    elif args.command=='demo':
        import numpy as np,pandas as pd
        from togetherplay.simulator import ACTIONS
        s=read_json(ROOT/'audit'/f'selection_{args.family}.json');method=s['selected_tabm']
        path=ROOT/'results/predictions'/f'{args.family}_{args.regime}_market{args.market:03d}.npz'
        z=np.load(path);games=pd.read_csv(ROOT/'data/games.csv.gz');ids=z['selected_'+method]
        print('SYNTHETIC OFFLINE DEMO / 模拟演示，不是实际Steam邀请')
        for i in ids:
            print(json.dumps({'user':int(z['u'][i]),'friend':int(z['v'][i]) if z['a'][i]>=2 else None,'game':str(games.iloc[int(z['g'][i])]['name']),
                  'action':ACTIONS[int(z['a'][i])],'predicted_net':float(z['pred_'+method][i]),'simulated_expected_net':float(z['expected'][i])},ensure_ascii=False))
        print('Expected net per roster user:',float(z['expected'][ids].sum()/len(z['roster'])))
    elif args.command in ['restore','full']:
        if args.dest is None:p.error('requires --dest in a new directory')
        dst=args.dest.resolve()
        if dst.exists():raise FileExistsError('Destination must be new; nothing is overwritten.')
        shutil.copytree(ROOT,dst,ignore=shutil.ignore_patterns('__pycache__','.git','*.pyc'))
        if args.command=='restore':
            subprocess.run([sys.executable,str(dst/'run.py'),'integrity'],cwd=dst,check=True)
            subprocess.run([sys.executable,str(dst/'run.py'),'replay'],cwd=dst,check=True)
            subprocess.run([sys.executable,str(dst/'run.py'),'verify'],cwd=dst,check=True)
        else:
            for cmd in ['backbone','train','evaluate','verify','replay']:
                subprocess.run([sys.executable,str(dst/'run.py'),cmd],cwd=dst,check=True)
        print('Completed:',args.command,str(dst))

if __name__=='__main__':main()
