#!/usr/bin/env python3
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from togetherplay.common import read_json,dump_json,seed_everything
from togetherplay.data import Dataset
from togetherplay.simulator import World
from togetherplay.experiment import load_model,predict
from togetherplay.models import branch_diagnostics
import torch

def main():
    cfg=read_json(ROOT/'configs/cpu_rebuild.json');seed_everything(cfg['seed'],cfg['threads']);w=World(Dataset(),cfg)
    z=np.load(ROOT/'data/simulation/coordination/validation.npz');c={k:z[k] for k in ['u','v','g','a','pair','context']};x=w.feature_matrix(c)
    selected=read_json(ROOT/'audit/selection_coordination.json');rows=[];diversity={}
    for name,r in selected['models'].items():
        m=load_model(ROOT/r['checkpoint']);predict(m,x,4096);times=[]
        for i in range(3):t=time.perf_counter();predict(m,x,4096);times.append(time.perf_counter()-t)
        rows.append(dict(model=name,rows=len(x),batch_size=4096,threads=cfg['threads'],median_seconds=float(np.median(times)),min_seconds=min(times),max_seconds=max(times),rows_per_second=len(x)/np.median(times),parameters=r['parameters'],checkpoint_bytes=(ROOT/r['checkpoint']).stat().st_size))
        if isinstance(m,torch.nn.Module):diversity[name]=branch_diagnostics(m,torch.from_numpy(x[:2048]))
    pd.DataFrame(rows).to_csv(ROOT/'results/model_inference_timing.csv',index=False);dump_json(ROOT/'audit/branch_diversity.json',diversity)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()

# 比较模型表现
