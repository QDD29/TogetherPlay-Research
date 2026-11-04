"""Independent result arithmetic, support checks and paired simulation summaries."""
from pathlib import Path
import json, hashlib, time, itertools
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results'
cfg=json.loads((ROOT/'configs/protocol.json').read_text())
paths=sorted(R.glob('*_s*/summary.csv'))+sorted(R.glob('*_s*/shift_*/summary.csv'))+sorted(R.glob('sensitivity/*_s*/summary.csv'))
df=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
sessions=pd.concat([pd.read_csv(p.parent/'sessions.csv') for p in paths],ignore_index=True)
df.to_csv(R/'all_results.csv',index=False);sessions.to_csv(R/'all_sessions.csv',index=False)
metrics=['mean_net_gain_per_pair','extra_joint_per_100_pairs','harmful_joint_per_100_pairs','negative_recipient_delta_per_pair','linked_pair_pct','unlinked_pair_pct','personal_pair_pct','single_invite_pair_pct','abstain_pair_pct','budget_utilization']
means=df.groupby(['world','policy'])[metrics].agg(['mean','std'])
means.columns=['_'.join(x) for x in means.columns];means.reset_index().to_csv(R/'world_summary.csv',index=False)
# bootstrap simulations within seed; seeds are reported separately, never as independent real people
contrasts=[]; rng=np.random.default_rng(824519)
for (world,seed),ss in sessions.groupby(['world','seed']):
 for other in ['independent','social_utility','direct_outcome','proposed_no_guard','response_aware']:
  l=ss[ss.policy=='proposed_safe'].set_index('session');r=ss[ss.policy==other].set_index('session')
  for metric,scale in [('net_gain',1/16),('harmful_joint',100/16),('new_joint',100/16)]:
   d=(l[metric]-r[metric]).to_numpy()*scale
   boots=d[rng.integers(0,len(d),size=(2000,len(d)))].mean(1)
   contrasts.append(dict(world=world,seed=int(seed),left='proposed_safe',right=other,metric=metric,mean=float(d.mean()),lo95=float(np.quantile(boots,.025)),hi95=float(np.quantile(boots,.975)),unit='per_pair' if metric=='net_gain' else 'per_100_pairs',conditioning='fixed real embeddings and synthetic world; sessions conditional iid, not real-user population CI'))
pd.DataFrame(contrasts).to_csv(R/'paired_session_contrasts.csv',index=False)
# Recompute every selected decision independently of experiment.evaluate
modes=np.array([0,1,2,3]+[m for g in range(8) for m in [4,5,6,7]])
cost=np.array([0,1,1,2,1,1,2,2])[modes]
checks=0; scalar_checks=0; maxerr=0.; total_decisions=0
hashes=[]
for p in paths:
 d=np.load(p.parent/'decisions.npz');s=pd.read_csv(p); n=len(d['uv']);idx=np.arange(n)
 assert len(d['uv'])==1600
 for st in range(0,n,16):assert len(np.unique(d['uv'][st:st+16]))==32;checks+=1
 for rec in s.to_dict('records'):
  a=d[rec['policy']]; assert np.all((a>=0)&(a<36));assert np.all(cost[a].reshape(-1,16).sum(1)<=24);checks+=2
  mm=modes[a];v=d['true_values'][idx,a];j=d['true_joint'][idx,a];dh=d['true_delta'][idx,a];h=j*(d['true_H'][idx,a].min(1)<.55)
  vals={'mean_net_gain_per_pair':v.mean(),'extra_joint_per_100_pairs':j.mean()*100,'harmful_joint_per_100_pairs':h.mean()*100,'negative_recipient_delta_per_pair':np.maximum(-dh,0).sum()/n,'linked_pair_pct':np.mean(mm==7)*100,'unlinked_pair_pct':np.mean(mm==6)*100,'personal_pair_pct':np.isin(mm,[1,2,3]).mean()*100,'single_invite_pair_pct':np.isin(mm,[4,5]).mean()*100,'abstain_pair_pct':np.mean(mm==0)*100,'budget_utilization':cost[a].sum()/(n//16*24)}
  for k,vv in vals.items():
   e=abs(vv-rec[k]);maxerr=max(maxerr,float(e));assert e<1e-6,(p,k,e);scalar_checks+=1
  total_decisions+=n
 # unconstrained true oracle must dominate every real policy under same budget
 oracle=d['true_values'][idx,d['oracle_unconstrained']].reshape(-1,16).sum(1)
 for rec in s.to_dict('records'):
  v=d['true_values'][idx,d[rec['policy']]].reshape(-1,16).sum(1)
  assert np.all(v<=oracle+1e-7);checks+=len(v)
 # verify original model hashes (shift paths point to parent trained models)
 parent=p.parent if (p.parent/'models.joblib').exists() else p.parent.parent
 frozen=json.loads((parent/'frozen_before_test.json').read_text());sha=hashlib.sha256((parent/'models.joblib').read_bytes()).hexdigest()
 assert sha==frozen['model_sha256'];checks+=1
 hashes.append({'run':str(p.parent.relative_to(ROOT)),'sha256':sha})
# Logs are actual sampled observations, experience absent when no joint outcome
for p in list(R.glob('*_s*/train_log.npz'))+list(R.glob('sensitivity/*_s*/train_log.npz')):
 d=np.load(p);assert np.isnan(d['joint_experience_feedback'][d['joint']==0]).all();assert np.isfinite(d['joint_experience_feedback'][d['joint']==1]).all();assert np.allclose(d['propensity'],1/36);checks+=3
# Recompute generic OPE absolute errors against counterfactual simulator truths
op=pd.concat([pd.read_csv(p.parent/'ope.csv') for p in paths],ignore_index=True)
for m in ['DR','IPS','DM']:op[f'{m}_abs_error']=abs(op[m]-op['truth_expected_net_gain'])
op.to_csv(R/'all_ope.csv',index=False);op.groupby('policy')[[f'{m}_abs_error' for m in ['DR','IPS','DM']]].agg(['mean','max']).to_csv(R/'ope_error_summary.csv')
resources=pd.DataFrame([json.loads(p.read_text()) for p in list(R.glob('*_s*/resource.json'))+list(R.glob('sensitivity/*_s*/resource.json'))]);resources.to_csv(R/'resources.csv',index=False)
predict=pd.DataFrame([dict(**json.loads(p.parent.joinpath('predictive_metrics.json').read_text()),run=str(p.parent.relative_to(R))) for p in paths]);predict.to_csv(R/'predictive_summary.csv',index=False)
summary={'status':'PASS','main_runs':18,'calibration_sensitivity_training_runs':18,'shift_test_runs':6,'policy_evaluations':len(df),'decision_rows_independently_recomputed':total_decisions,'scalar_metrics_independently_recomputed':scalar_checks,'max_numeric_difference':maxerr,'checks':checks,'model_hashes':hashes,'training_seconds_sum':float(resources.train_seconds.sum()),'runtime_sum_not_including_shift':float(resources.total_seconds.sum()),'max_peak_RSS_MiB':float(resources.peak_RSS_MiB.max()),'VRAM':'NOT_MEASURED_CPU_ONLY','uncertainty_scope':'synthetic worlds conditional on one real LightGCN checkpoint; not real causal or population evidence'}
(R/'independent_verification.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='model_hashes'},indent=2))
