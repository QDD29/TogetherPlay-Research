"""Once-only, predeclared fresh-event holdout for the post-test guard supplement.

No V1 file is overwritten. The original TabM8 is scored on exactly the same new
candidate pools to isolate the deterministic projection from event randomness.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from constant_feature_guard import ROOT,PROTOCOL,APPLICATION,read_json,write_json,sha256,verify_frozen,load_model,predict
from togetherplay.data import Dataset
from togetherplay.simulator import World,market_candidates,EXPOSURES
from togetherplay.allocation import greedy,exact,validate_allocation

OUTPUT=ROOT/'results/constant_guard'

def validate_inputs():
    p=read_json(PROTOCOL);a=read_json(APPLICATION)
    assert a['status']=='PASS' and a['evaluation_identifiers']==38
    assert a['protocol_sha256']==sha256(PROTOCOL)
    assert a['implementation_sha256']==sha256(ROOT/'scripts/constant_feature_guard.py')
    for r in a['records']:
        assert sha256(ROOT/r['guard_checkpoint'])==r['guard_sha256']
        assert sha256(ROOT/r['source_checkpoint'])==r['source_sha256']
    return p,a,verify_frozen(p)

def grouped_update(acc,key,p,y):
    p=np.asarray(p,dtype=np.float64);y=np.asarray(y,dtype=np.float64);e=p-y
    v=acc[key];v[0]+=len(y);v[1]+=float(np.abs(e).sum());v[2]+=float(np.square(e).sum());v[3]+=float(e.sum());v[4]+=float(p.sum());v[5]+=float(y.sum())

def bootstrap_difference(a,b,den,repeats,seed):
    rng=np.random.default_rng(seed);n=len(a);idx=rng.integers(n,size=(repeats,n))
    values=(a-b)[idx].sum(1)/den[idx].sum(1)
    return np.quantile(values,[.025,.975]).tolist()

def run():
    p,app,integrity_before=validate_inputs()
    if OUTPUT.exists():raise RuntimeError('The guarded holdout output already exists. Refusing a second run or overwrite.')
    OUTPUT.mkdir();pred_dir=OUTPUT/'predictions';pred_dir.mkdir()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    protocol_hash=sha256(PROTOCOL);app_hash=sha256(APPLICATION);script_hash=sha256(Path(__file__))
    started=time.perf_counter();config=p['config']
    start_record=dict(status='STARTED',started_utc=datetime.now(timezone.utc).isoformat(),study_id=p['study_id'],protocol_sha256=protocol_hash,guard_application_sha256=app_hash,implementation_sha256=script_hash,
        study_scope=p['study_scope'],holdout=p['holdout'],bootstrap=p['bootstrap'],checkpoint_records=app['records'],v1_integrity_before=integrity_before)
    write_json(OUTPUT/'run_manifest.json',start_record)
    d=Dataset();w=World(d,config);mp=np.load(ROOT/'data/train_features.npz')['game_stats'][:,0].astype(np.int8)
    app_records={(r['family'],r['model']):r for r in app['records']}
    market_rows=[];error_rows=[];group_errors=defaultdict(lambda:[0,0.,0.,0.,0.,0.]);files=[]
    solver_failures=[]
    try:
        for family_index,family in enumerate(p['family_order']):
            frozen=p['models'][family];chosen=frozen['selected_tabm']
            models={name:load_model(ROOT/app_records[(family,name)]['guard_checkpoint']) for name in frozen['models']}
            models['original_tabm8']=load_model(ROOT/frozen['models']['tabm8']['source_checkpoint'])
            policies={name:r['original_policy'] for name,r in frozen['models'].items()}
            policies['original_tabm8']=frozen['models']['tabm8']['original_policy']
            observed_pairs=np.load(ROOT/f'data/simulation/{family}/observed_train_pairs.npy')
            for regime,split,base_seed in [('A','train',150000),('B','test',160000)]:
                for market in range(p['holdout']['markets_per_family_regime']):
                    candidate_seed=base_seed+market
                    execution_seed=180000+family_index*2000+(1000 if regime=='B' else 0)+market
                    c,roster=market_candidates(d,w,split,candidate_seed,config['market'],observed_pairs if regime=='A' else None)
                    truth=w.execute(c,family,execution_seed)
                    x=w.feature_matrix(c);budget=int(config['market']['budget_fraction']*len(roster));a=c['a'];flags=mp[c['g']]
                    predictions={name:predict(model,x) for name,model in models.items()}
                    for values in predictions.values():values[a==0]=0.
                    archive=dict(**c,roster=roster,**truth)
                    archive.update({'pred_'+name:values for name,values in predictions.items()})
                    methods={name:(name,'joint','greedy') for name in models}
                    methods.update(personal_only=(chosen,'personal','greedy'),fixed_partner=(chosen,'fixed_partner','greedy'),invite_only=(chosen,'invite_only','greedy'),double_only=(chosen,'double_only','greedy'),milp=(chosen,'joint','milp'),no_recommendation=(chosen,'none','none'),oracle=(chosen,'joint','oracle'))
                    for method,(score_model,mode,solver) in methods.items():
                        policy=policies[score_model];metadata={}
                        if solver=='none':ids=np.empty(0,np.int32)
                        elif solver=='milp':
                            scores=predictions[score_model].copy();scores[a>=2]-=policy['penalty'];ids,metadata=exact(c,scores,budget)
                        elif solver=='oracle':ids,metadata=exact(c,truth['expected'],budget)
                        else:ids=greedy(c,predictions[score_model],budget,policy['alpha'],policy['penalty'],mode)
                        checked=validate_allocation(c,ids,budget);checked['assigned_users']=checked.pop('users')
                        archive['selected_'+method]=ids
                        if metadata and not metadata.get('success',False):solver_failures.append(dict(family=family,regime=regime,market=market,method=method,**metadata))
                        market_rows.append(dict(family=family,regime=regime,market=market,method=method,score_model=score_model,users=len(roster),candidates=len(a),budget=budget,expected_sum=float(truth['expected'][ids].sum(dtype=np.float64)),realized_sum=float(truth['realized'][ids].sum(dtype=np.float64)),joint_actions=int(np.sum(a[ids]>=2)),nonmultiplayer_personal_actions=int(np.sum((a[ids]==1)&(flags[ids]==0))),**checked,milp_gap=metadata.get('gap'),milp_success=metadata.get('success'),candidate_seed=candidate_seed,execution_seed=execution_seed))
                    active=a>0
                    groups={'active':active,'multiplayer_active':active&(flags==1),'nonmultiplayer_active':active&(flags==0)}
                    for action in range(6):
                        for flag in [0,1]:groups[f'action_{action}_mp_{flag}']=(a==action)&(flags==flag)
                    for model,values in predictions.items():
                        e=values[active].astype(np.float64)-truth['expected'][active].astype(np.float64)
                        error_rows.append(dict(family=family,regime=regime,market=market,model=model,rows=int(active.sum()),sum_abs_error=float(np.abs(e).sum()),sum_sq_error=float(np.square(e).sum()),sum_error=float(e.sum())))
                        for group,idx in groups.items():grouped_update(group_errors,(family,regime,model,group),values[idx],truth['expected'][idx])
                    path=pred_dir/f'{family}_{regime}_market{market:03d}.npz'
                    np.savez_compressed(path,**archive)
                    files.append(dict(family=family,regime=regime,market=market,candidate_seed=candidate_seed,execution_seed=execution_seed,candidates=len(a),users=len(roster),active_candidates=int(active.sum()),nonmultiplayer_active_candidates=int(((a>0)&(flags==0)).sum()),file=str(path.relative_to(ROOT)),sha256=sha256(path)))
                pd.DataFrame(market_rows).to_csv(OUTPUT/'market_metrics.csv',index=False)
                pd.DataFrame(error_rows).to_csv(OUTPUT/'prediction_error_sums.csv',index=False)
                pd.DataFrame(files).to_csv(OUTPUT/'candidate_files.csv',index=False)
                write_json(OUTPUT/'progress.json',dict(status='RUNNING',completed_markets=len(files),family=family,regime=regime,elapsed_seconds=time.perf_counter()-started,protocol_sha256=protocol_hash))
                print('GUARD_EVALUATED',family,regime,'markets',len(files),flush=True)
        assert len(files)==1280
        df=pd.DataFrame(market_rows);summary=[]
        for (family,regime,method),g in df.groupby(['family','regime','method']):
            summary.append(dict(family=family,regime=regime,method=method,markets=len(g),users=int(g.users.sum()),expected_net_per_user=float(g.expected_sum.sum()/g.users.sum()),realized_net_per_user=float(g.realized_sum.sum()/g.users.sum()),joint_actions=int(g.joint_actions.sum()),nonmultiplayer_personal_actions=int(g.nonmultiplayer_personal_actions.sum()),mean_exposures=float(g.exposures.mean())))
        pd.DataFrame(summary).to_csv(OUTPUT/'main_comparison.csv',index=False)
        errors=[]
        for (family,regime,model),g in pd.DataFrame(error_rows).groupby(['family','regime','model']):
            n=int(g.rows.sum());errors.append(dict(family=family,regime=regime,model=model,rows=n,mae=float(g.sum_abs_error.sum()/n),rmse=float(np.sqrt(g.sum_sq_error.sum()/n)),bias=float(g.sum_error.sum()/n)))
        pd.DataFrame(errors).to_csv(OUTPUT/'prediction_metrics.csv',index=False)
        grouped=[]
        for (family,regime,model,group),(n,sae,sse,bias,ps,ys) in sorted(group_errors.items()):
            grouped.append(dict(family=family,regime=regime,model=model,group=group,rows=n,sum_abs_error=sae,sum_sq_error=sse,sum_error=bias,prediction_sum=ps,truth_sum=ys,mae=sae/n if n else None,rmse=float(np.sqrt(sse/n)) if n else None,bias=bias/n if n else None))
        pd.DataFrame(grouped).to_csv(OUTPUT/'prediction_error_groups.csv',index=False)
        contrasts=[]
        for family in p['family_order']:
            chosen=p['models'][family]['selected_tabm']
            for regime in ['A','B']:
                g=df[(df.family==family)&(df.regime==regime)]
                a=g[g.method==chosen].sort_values('market');assert len(a)==80
                for baseline in sorted(set(g.method)-{chosen}):
                    b=g[g.method==baseline].sort_values('market')
                    assert np.array_equal(a.market.to_numpy(),b.market.to_numpy()) and np.array_equal(a.users.to_numpy(),b.users.to_numpy())
                    av=a.expected_sum.to_numpy();bv=b.expected_sum.to_numpy();den=a.users.to_numpy()
                    ci=bootstrap_difference(av,bv,den,p['bootstrap']['resamples'],p['bootstrap']['seed'])
                    value=float(av.sum()/den.sum());base=float(bv.sum()/den.sum())
                    contrasts.append(dict(family=family,regime=regime,method=chosen,baseline=baseline,value=value,baseline_value=base,difference=value-base,relative_percent=100*(value-base)/base if base else None,ci_low=float(ci[0]),ci_high=float(ci[1]),scope=p['bootstrap']['scope']))
        pd.DataFrame(contrasts).to_csv(OUTPUT/'paired_contrasts.csv',index=False)
        assert sha256(PROTOCOL)==protocol_hash and sha256(APPLICATION)==app_hash and sha256(Path(__file__))==script_hash
        for r in app['records']:assert sha256(ROOT/r['guard_checkpoint'])==r['guard_sha256']
        integrity_after=verify_frozen(p)
        completion=dict(status='COMPLETED',study_id=p['study_id'],study_scope=p['study_scope'],protocol_sha256=protocol_hash,guard_application_sha256=app_hash,implementation_sha256=script_hash,completed_utc=datetime.now(timezone.utc).isoformat(),markets=len(files),method_market_rows=len(market_rows),model_market_prediction_rows=len(error_rows),grouped_error_rows=len(grouped),all_guard_checkpoints_unchanged=True,v1_integrity_after=integrity_after,solver_non_success_count=len(solver_failures),solver_non_success=solver_failures,primary_analysis=p['primary_analysis'],event_holdout_scope=p['holdout']['scope'],policies='Original V1 selected policies kept. No guard policy-validation optimization performed.',elapsed_seconds=time.perf_counter()-started)
        write_json(OUTPUT/'evaluation_complete.json',completion);write_json(ROOT/'audit/constant_guard_evaluation.json',completion)
        write_json(OUTPUT/'progress.json',dict(status='COMPLETED',completed_markets=len(files),elapsed_seconds=completion['elapsed_seconds']))
        print(json.dumps(completion,ensure_ascii=False),flush=True)
    except Exception as exc:
        write_json(OUTPUT/'failure.json',dict(status='FAIL',error=repr(exc),completed_markets=len(files),elapsed_seconds=time.perf_counter()-started,protocol_sha256=protocol_hash,action='No seed replacement or automatic rerun. Preserve this failure record.'))
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['run','verify-inputs']);args=parser.parse_args()
    if args.operation=='run':run()
    else:
        p,a,integrity=validate_inputs();print(json.dumps(dict(status='PASS',protocol_sha256=sha256(PROTOCOL),guard_identities=a['evaluation_identifiers'],integrity=integrity),ensure_ascii=False))

# 用留出的数据检查修复结果
