#!/usr/bin/env python3
"""Retrain one validation-selected TabM configuration from fresh initialization."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from togetherplay.common import read_json,dump_json,seed_everything
from togetherplay.data import Dataset
from togetherplay.simulator import World
from togetherplay.experiment import layout_of,fit_one,load_model,predict

def main():
    cfg=read_json(ROOT/'configs/cpu_rebuild.json');seed_everything(cfg['seed'],cfg['threads']);w=World(Dataset(),cfg)
    selected=read_json(ROOT/'audit/selection_coordination.json');name=selected['selected_tabm'];record=selected['models'][name]
    tr=np.load(ROOT/'data/simulation/coordination/training.npz');valid=tr['feedback_complete'];c={k:tr[k][valid] for k in ['u','v','g','a','pair','context']};x=w.feature_matrix(c)
    va=np.load(ROOT/'data/simulation/coordination/validation.npz');cv={k:va[k] for k in ['u','v','g','a','pair','context']};xv=w.feature_matrix(cv)
    out=ROOT/'audit/refit'
    if (ROOT/'audit/frozen_configuration_refit.json').exists():out=ROOT/'audit/reruns/refit'
    out.mkdir(parents=True,exist_ok=True)
    model,info=fit_one(name,record['training_spec'],layout_of(w),x,tr['label'][valid],tr['weight'][valid],xv,va['expected'],cfg['seed'],cfg['threads'],out/'refit.pt')
    original=load_model(ROOT/record['checkpoint']);a=predict(original,xv);b=predict(model,xv);error=float(np.max(abs(a-b)))
    np.savez_compressed(out/'validation_comparison.npz',original=a,refit=b)
    result=dict(status='PASS' if error<=1e-6 else 'FAIL',model=name,original_checkpoint=record['checkpoint'],rows=len(a),max_abs_error=error,selected_epoch_original=record['selected_epoch'],selected_epoch_refit=info['selected_epoch'],training_seconds=info['training_seconds'],scope='One frozen configuration retrained; full search not rerun')
    report=ROOT/'audit/frozen_configuration_refit.json'
    if report.exists():report=ROOT/'audit/reruns/frozen_configuration_refit.json'
    dump_json(report,result);print(result)
    if result['status']!='PASS':raise SystemExit(1)
if __name__=='__main__':main()

# 按固定参数重新训练
