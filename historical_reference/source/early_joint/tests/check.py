from pathlib import Path
import sys,itertools,json,copy,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import *
checks=[]
def ok(name,cond):
 assert cond,name
 checks.append(name)
rng=np.random.default_rng(314)
# Independent brute force over all action combinations, not calling DP recurrence.
for trial in range(12):
 v=rng.normal(size=(3,len(COST)));v[:,0]=0;b=int(rng.integers(0,7));a=budget_dp(v,b)
 mx=max(sum(v[i,aa[i]] for i in range(3)) for aa in itertools.product(range(len(COST)),repeat=3) if COST[list(aa)].sum()<=b)
 ok(f'dp_bruteforce_{trial}',abs(v[np.arange(3),a].sum()-mx)<1e-9)
D=SteamInputs();tr,va,te=D.partitions(17);W=make_world(D,tr,32,17,'heterogeneous','train')
ok('users_disjoint',not set(tr)&set(te) and not set(tr)&set(va) and not set(te)&set(va))
for lo in range(0,32,16):ok(f'no_user_conflict_{lo}',len(set(W['uv'][lo:lo+16].flatten()))==32)
for i,(u,v) in enumerate(W['uv']):
 ok(f'owned_by_both_{i}',set(W['items'][i]).issubset(set(D.lists[u])&set(D.lists[v])))
ok('joint_bound',np.all(W['p']<=(1-W['org'][:,None])*W['ov'][:,None]+1e-10))
ok('none_zero',np.array_equal(W['value'][:,0],np.zeros(32)))
# Independent finite-state analytical reconstruction: organic, triggered joint, solo fallback.
new=W['org'][:,None,None]*W['org_h'][:,None,:]+W['p'][:,:,None]*W['H']+((1-W['org'][:,None])-W['p'])[:,:,None]*(W['b0'][:,None,:]+W['r']*(W['S']-W['b0'][:,None,:]))
ind=(new-W['base'][:,None,:]).sum(-1)-PRICE
ok('expected_value_independent',np.max(abs(ind-W['value']))<3e-7)
L=log_actions(W,3000,14);by=[]
for a in range(len(COST)):
 m=L['action']==a
 obs=(L['y'][m]-W['base'][L['row'][m]].sum(1)-PRICE[a]).mean()
 expected=W['value'][L['row'][m],a].mean();by.append(abs(obs-expected))
ok('montecarlo_mean_vs_expectation',max(by)<.035)
ok('utility_mask_only_after_play',np.all(np.isnan(L['utility'][L['joint']==0])))
W0=make_world(D,tr,32,17,'no_overlap','train');ok('zero_overlap_no_joint',np.all(W0['p']==0))
# Numerical checkpoint isolation: hidden potential outcomes must not affect non-oracle policies.
modelpath=ROOT/'results/heterogeneous_s17/models.joblib'
if modelpath.exists():
 models=joblib.load(modelpath);p1,_=predict(W,models);W2=copy.deepcopy(W)
 for k in ('hu','hv','H','p','delta','value'):W2[k]=rng.normal(size=W2[k].shape)
 p2,_=predict(W2,models)
 for k in p1:
  if not k.startswith('oracle'):ok('truth_isolation_'+k,np.array_equal(p1[k],p2[k]))
print(json.dumps({'checks_passed':len(checks),'checks':checks,'max_monte_carlo_error':max(by)},indent=2))
