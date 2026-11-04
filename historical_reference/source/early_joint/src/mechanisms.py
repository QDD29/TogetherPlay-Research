"""Predeclared partner-label control plus matched-information factorization and action ablations.
Additional ablation configurations fixed after main results: exploratory, never re-select main parameters.
"""
import sys,json,time,resource,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
from experiment import *

def scores_with_utility(W,pr,hu,hv,guard=True):
 H=np.stack([hu[:,GAME],hv[:,GAME]],-1);p=pr['p']
 delta=p[:,:,None]*(H-W['b0'][:,None,:])+((1-W['org'][:,None])-p)[:,:,None]*W['r']*(W['S']-W['b0'][:,None,:])
 q=delta.sum(-1)-PRICE;q[:,0]=0
 if guard:
  bad=((H.min(-1)<.55)|(delta.min(-1)<-.01))&(MODES[None,:]>=4);q[bad]=-np.inf
 return q

def policies(W,model,lt,wt,seed):
 vals,pr=predict(W,model);out={'full_ordered':vals['proposed_safe']}
 out['no_experience_gain']=scores_with_utility(W,pr,W['su'],W['sv'])
 if model['fixed'] is not None:
  pu=np.c_[W['zu'],W['zv']];pv=np.c_[W['zv'],W['zu']]
  hu=np.clip(W['su']+model['fixed'].predict(pu)[:,None],0,1);hv=np.clip(W['sv']+model['fixed'].predict(pv)[:,None],0,1)
 else:hu,hv=W['su'],W['sv']
 out['item_invariant_friend_gain']=scores_with_utility(W,pr,hu,hv)
 h=(pr['hu']+pr['hv'])/2;out['force_symmetric_utility']=scores_with_utility(W,pr,h,h)
 joint=lt['joint'].astype(bool);r=lt['row'][joint];g=GAME[lt['action'][joint]]
 if len(r)>=20:
  X=np.r_[wt['fu'][r,g],wt['fv'][r,g]];y=lt['utility'][joint].T.reshape(-1)
  # own(0:6), game(12:18), own*game(24:30), own solo index42; excludes partner and all partner terms
  cols=np.r_[np.arange(0,6),np.arange(12,18),np.arange(24,30),42]
  no=reg(seed);no.fit(X[:,cols],y)
  hu=no.predict(W['fu'].reshape(-1,44)[:,cols]).reshape(W['su'].shape);hv=no.predict(W['fv'].reshape(-1,44)[:,cols]).reshape(W['sv'].shape)
  out['no_partner_head']=scores_with_utility(W,pr,np.clip(hu,0,1),np.clip(hv,0,1))
  rng=np.random.default_rng(seed+93574);X=X.copy();ix=rng.permutation(len(X));X[:,6:12]=X[ix,6:12];X[:,43]=X[ix,43];a,b,gg=X[:,:6],X[:,6:12],X[:,12:18];X[:,18:24]=a*b;X[:,30:36]=b*gg;X[:,36:42]=a*b*gg
  sh=reg(seed);sh.fit(X,y)
  hu=sh.predict(W['fu'].reshape(-1,44)).reshape(W['su'].shape);hv=sh.predict(W['fv'].reshape(-1,44)).reshape(W['sv'].shape)
  out['shuffled_partner_head']=scores_with_utility(W,pr,np.clip(hu,0,1),np.clip(hv,0,1))
 for name,allowed in [('single_side_only',[4,5]),('dual_unlinked_only',[6]),('dual_linked_only',[7])]:
  q=vals['proposed_safe'].copy();q[:,(MODES>=4)&~np.isin(MODES,allowed)]=-np.inf;out[name]=q
 return out

def summary(W,name,values,seed,world):
 choices=np.concatenate([budget_dp(values[i:i+16],24) for i in range(0,len(W['uv']),16)]);i=np.arange(len(choices));j=W['p'][i,choices];H=W['H'][i,choices]
 return dict(world=world,seed=seed,ablation=name,mean_net_gain=W['value'][i,choices].mean(),harmful_joint_per100=(j*(H.min(1)<.55)).mean()*100,extra_joint_per100=j.mean()*100,linked_pct=np.mean(MODES[choices]==7)*100)

def main():
 t=time.perf_counter();D=SteamInputs();rows=[];ties=[]
 for world in ['heterogeneous','coordination_high','asymmetric']:
  for seed in CFG['seeds']:
   tr,va,te=D.partitions(seed);Wtr=make_world(D,tr,6400,seed,world,'train');lt=log_actions(Wtr,4,seed+100);W=make_world(D,te,1600,seed,world,'test');model=joblib.load(ROOT/'results'/f'{world}_s{seed}'/'models.joblib')
   for name,v in policies(W,model,lt,Wtr,seed).items():rows.append(summary(W,name,v,seed,world))
   v,_=predict(W,model)
   for method in ['group_average','least_misery','proposed_safe']:
    base=v[method];tar=MODES==7
    tiecount=np.isclose(base[:,tar],base[:,tar].max(1)[:,None],atol=1e-7,rtol=0).sum(1)
    for ti in range(5):
     # Independent noise only for machine-equal tie decisions; not outcome-dependent
     rng=np.random.default_rng(seed+ti+447);perturbed=base+rng.uniform(-1e-10,1e-10,base.shape);d=summary(W,method,perturbed,seed,world);d.update(repeat=ti,pairs_with_multiple_best_linked_pct=float(np.mean(tiecount>1)*100));ties.append(d)
 pd.DataFrame(rows).to_csv(ROOT/'results/mechanism_ablations.csv',index=False);pd.DataFrame(ties).to_csv(ROOT/'results/tie_sensitivity.csv',index=False)
 (ROOT/'results/mechanism_resources.json').write_text(json.dumps({'seconds':time.perf_counter()-t,'peak_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'status':'completed; added exploratory ablations; primary models unchanged'},indent=2));print('mechanisms',len(rows),'tie_runs',len(ties),flush=True)
if __name__=='__main__':main()
