#!/usr/bin/env python3
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from togetherplay.common import read_json,dump_json,seed_everything
from togetherplay.data import Dataset
from togetherplay.simulator import World
from togetherplay.experiment import load_model,predict
from togetherplay.allocation import greedy

def main():
    cfg=read_json(ROOT/'configs/cpu_rebuild.json');seed_everything(cfg['seed'],cfg['threads']);d=Dataset();w=World(d,cfg);checks=[];t=time.perf_counter()
    for family in cfg['families']:
        selected=read_json(ROOT/'audit'/f'selection_{family}.json')
        for name,record in selected['models'].items():
            m=load_model(ROOT/record['checkpoint']);max_error=0.;same=True;count=0
            for regime,index in [('A',0),('B',0),('B',17)]:
                z=np.load(ROOT/'results/predictions'/f'{family}_{regime}_market{index:03d}.npz')
                c={k:z[k] for k in ['u','v','g','a','pair','context']};yp=predict(m,w.feature_matrix(c));yp[c['a']==0]=0.
                err=float(np.max(abs(yp-z['pred_'+name])));max_error=max(max_error,err)
                pol=record['validation_policy'];ids=greedy(c,yp,int(cfg['market']['budget_fraction']*len(z['roster'])),pol['alpha'],pol['penalty'])
                same &= np.array_equal(ids,z['selected_'+name]);count+=len(yp)
            checks.append(dict(family=family,model=name,rows=count,max_abs_error=max_error,actions_identical=bool(same),passed=bool(max_error<=1e-6 and same)))
    result=dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL',root=str(ROOT),checks=checks,models=len(checks),rows=sum(c['rows'] for c in checks),elapsed_seconds=time.perf_counter()-t)
    report=ROOT/'audit'/'new_model_replay.json'
    if report.exists():report=ROOT/'audit'/'reruns'/'new_model_replay.json'
    dump_json(report,result);print(result)
    if result['status']!='PASS':raise SystemExit(1)
if __name__=='__main__':main()

# 回放新模型结果
