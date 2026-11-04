"""Inspect or verify this release; rebuild into a new directory from the original archive."""
import argparse,os,subprocess,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def call(script,*args):
    env=os.environ.copy();env.setdefault('OPENBLAS_NUM_THREADS','1');env.setdefault('OMP_NUM_THREADS','1')
    subprocess.run([sys.executable,str(ROOT/'src'/script),*map(str,args)],check=True,env=env)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['demo','verify','rebuild']);p.add_argument('--archive',type=Path);p.add_argument('--dest',type=Path);p.add_argument('--view',default='dense_capped2000');a=p.parse_args()
    if a.command=='demo':call('load_dataset.py','--root',ROOT,'--view',a.view)
    elif a.command=='verify':
        args=['--root',ROOT,'--report',ROOT/'audit/verification_latest.json']
        if a.archive:args+=['--archive',a.archive]
        call('verify_dataset.py',*args)
    else:
        if not a.archive or not a.dest:p.error('rebuild needs --archive and --dest')
        if a.dest.exists():p.error('Destination must be new; original output is never overwritten')
        a.dest.mkdir(parents=True)
        for x in ['src','configs']:shutil.copytree(ROOT/x,a.dest/x)
        for x in ['data','audit','docs']:(a.dest/x).mkdir()
        shutil.copy2(ROOT/'requirements.txt',a.dest/'requirements.txt');shutil.copy2(ROOT/'run.py',a.dest/'run.py')
        cache=a.dest/'work_cache';cache.mkdir()
        call('prepare_source.py','--archive',a.archive,'--cache',cache)
        # The preparation log is an execution record, not an input to the selection algorithm.
        (cache/'preparation.log').write_text('Rebuilt using run.py; terminal output contains stage logs.\n')
        call('profile_bounded_cores.py','--cache',cache,'--config',a.dest/'configs/build.json')
        call('build_dataset.py','--archive',a.archive,'--cache',cache,'--out',a.dest)
        call('verify_dataset.py','--root',a.dest,'--archive',a.archive)
        call('write_readme.py','--root',a.dest)
        print('Rebuilt dataset:',a.dest)
if __name__=='__main__':main()
