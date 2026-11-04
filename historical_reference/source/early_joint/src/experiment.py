"""Executable semi-synthetic action-level Steam coordination study.
All social, availability, acceptance and experience outcomes below are generated assumptions.
Models never receive true counterfactual outcomes as training features.
"""
from __future__ import annotations
import argparse,json,time,hashlib,resource,itertools,sys,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import log_loss,mean_absolute_error,brier_score_loss
from xgboost import XGBRegressor,XGBClassifier
import joblib
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'configs/protocol.json').read_text())
MODES=np.array([0,1,2,3]+[a for _ in range(CFG['candidate_games_per_pair']) for a in [4,5,6,7]],dtype=int)
GAME=np.array([0,0,0,0]+[g for g in range(CFG['candidate_games_per_pair']) for _ in range(4)],dtype=int)
COST=np.array(CFG['costs'])[MODES];PRICE=COST*CFG['cost_per_exposure']+(MODES==7)*CFG['linked_cost_extra']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def budget_dp(values,budget):
 """Exact multiple-choice knapsack for disjoint pair opportunities. Abstain costs 0."""
 n,m=values.shape;dp=np.full((n+1,budget+1),-np.inf);dp[0,0]=0;pick=np.full((n+1,budget+1),-1,int)
 # each cost has at most one relevant action for each pair
 best=np.array([[np.flatnonzero(COST==c)[np.argmax(values[i,COST==c])] for c in (0,1,2)] for i in range(n)])
 for i in range(n):
  for c in (0,1,2):
   a=best[i,c];v=values[i,a];cand=dp[i,:budget+1-c]+v;target=dp[i+1,c:];mask=cand>target+1e-12
   target[mask]=cand[mask];pick[i+1,c:][mask]=a
 b=int(np.argmax(dp[n]));out=[]
 for i in range(n,0,-1):
  a=pick[i,b];assert a>=0;out.append(a);b-=int(COST[a])
 return np.array(out[::-1])

class SteamInputs:
 def __init__(self):
  f=np.load(ROOT/'data/real_features.npz');self.z=f['user_context'];self.g=f['game_context'];self.s=f['solo_proxy'];self.eligible=f['eligible'];self.ids=f['coop_item_ids'];self.own=sparse.load_npz(ROOT/'data/coop_owned.npz');self.lists=[self.own[u].indices for u in range(self.own.shape[0])]
 def partitions(self,seed):
  u=np.random.default_rng(seed).permutation(self.eligible);return u[:int(len(u)*.6)],u[int(len(u)*.6):int(len(u)*.8)],u[int(len(u)*.8):]
 def pairs(self,users,n,rng):
  K=CFG['candidate_games_per_pair'];uv=[];games=[];tries=0
  # No repeated user within a session; constructed opportunities, NOT friendships.
  while len(uv)<n:
   taken=set()
   for _ in range(CFG['session_pairs']):
    for attempt in range(1000):
     u,v=rng.choice(users,2,replace=False);tries+=1
     if u in taken or v in taken:continue
     common=np.intersect1d(self.lists[u],self.lists[v],assume_unique=True)
     if len(common)<K:continue
     # Mix jointly promising, individually distinctive and randomly retrieved items; training scores only.
     joint=(self.s[u,common]+self.s[v,common])/2
     top=common[np.argsort(-joint,kind='stable')[:min(len(common),32)]]
     keep=rng.choice(top,K//2,replace=False);rest=np.setdiff1d(common,keep)
     keep=np.r_[keep,rng.choice(rest,K-len(keep),replace=False)];rng.shuffle(keep)
     uv.append([u,v]);games.append(keep);taken.update([u,v]);break
    else:raise RuntimeError('Insufficient legitimate owned candidate pairs')
    if len(uv)>=n:break
  return np.array(uv),np.array(games),tries

def make_world(D,users,n,seed,world,split):
 rng=np.random.default_rng(seed+{'train':0,'val':100000,'test':200000,'shift':300000}[split]);uv,it,tries=D.pairs(users,n,rng);K=it.shape[1]
 zu=D.z[uv[:,0]];zv=D.z[uv[:,1]];g=D.g[it];su=D.s[uv[:,0,None],it];sv=D.s[uv[:,1,None],it]
 b0=np.column_stack([.38+.04*zu[:,5],.38+.04*zv[:,5]]).astype('f')
 # Best personal game utility among current candidate library, not true user satisfaction.
 best=np.column_stack([su.max(1)+.03,sv.max(1)+.03]);best=np.minimum(best,.74)
 ov=rng.uniform(.45,1,n);org=rng.uniform(.02,.28,n);bar=rng.uniform(.05,.95,n);iu=rng.uniform(.1,.8,n);iv=rng.uniform(.1,.8,n)
 if world=='organic_high':org=rng.uniform(.85,.99,n)
 if world=='coordination_high':org=rng.uniform(.01,.1,n);bar=rng.uniform(.8,1,n);iu=rng.uniform(.02,.2,n);iv=rng.uniform(.02,.2,n)
 if world=='no_overlap':ov[:]=0
 def delta(z,w):
  # non-additive, ordered user-partner-game response; no predictor uses these coefficients
  raw=1.5*(z[:,None,0]-w[:,None,0])*g[:,:,0]+1.2*z[:,None,1]*w[:,None,2]*g[:,:,1]+.8*z[:,None,3]*g[:,:,2]-.5*abs(z[:,None,4]-w[:,None,4])
  return .36*np.tanh(raw+.45)
 du,dv=delta(zu,zv),delta(zv,zu)
 if world=='no_social':du[:]=0;dv[:]=0
 if world=='asymmetric':
  signed=.34*np.tanh(2.0*(zu[:,None,0]-zv[:,None,0])*g[:,:,0]);du=signed+.02;dv=-signed-.04
 if world=='nonlinear_shift':
  du=.32*np.sin(3*(zu[:,None,0]+zv[:,None,1])*g[:,:,3]);dv=.32*np.sin(3*(zv[:,None,0]+zu[:,None,1])*g[:,:,4])
 hu=np.clip(su+du,.02,.98);hv=np.clip(sv+dv,.02,.98)
 # People may accept but later be disappointed: willingness and experienced quality are separate.
 au=expit(4*(su-.42)+.25*zu[:,None,2]);av=expit(4*(sv-.42)+.25*zv[:,None,2])
 ru=.55+.25*su;rv=.55+.25*sv
 # An organic activity is already committed to, and exposures cannot steal it in this world.
 og=np.argmax((su+sv)/2,1);org_h=np.column_stack([hu[np.arange(n),og],hv[np.arange(n),og]])
 base=org[:,None]*org_h+(1-org[:,None])*b0
 # Feature vectors: observed pre-action synthetic context and frozen real embeddings, never IDs/outcomes.
 A=np.repeat(zu[:,None,:],K,1);B=np.repeat(zv[:,None,:],K,1)
 def feat(a,b,s1,s2):return np.concatenate([a,b,g,a*b,a*g,b*g,a*b*g,s1[:,:,None],s2[:,:,None]],axis=2).astype('f')
 fu=feat(A,B,su,sv);fv=feat(B,A,sv,su)
 # Personal and candidate actions all use the same episode-level context.
 cx=np.column_stack([ov,org,bar,iu,iv,b0,best]).astype('f')
 modeoh=np.eye(8,dtype='f')[MODES];M=len(MODES)
 FX=np.concatenate([fu[:,GAME],np.repeat(cx[:,None,:],M,1),np.broadcast_to(modeoh,(n,M,8))],axis=2)
 # Mode-independent context to model no-intervention baseline in generic outcome learning.
 H=np.stack([hu[:,GAME],hv[:,GAME]],axis=-1);S=np.stack([su[:,GAME],sv[:,GAME]],axis=-1)
 p=np.zeros((n,M));r=np.zeros((n,M,2));accept=np.stack([au[:,GAME],av[:,GAME]],-1)
 for a,m in enumerate(MODES):
  if m in (1,2,3):
   if m in (1,3):r[:,a,0]=.75
   if m in (2,3):r[:,a,1]=.75
   S[:,a]=best
  elif m>=4:
   contact=(1-bar)*(iu if m==4 else iv if m==5 else .7) if m in (4,5,6) else .80+.18*bar
   if world=='no_social' and m==7:contact=(1-bar)*.7 # no coordination advantage, negative control
   p[:,a]=(1-org)*ov*accept[:,a,0]*accept[:,a,1]*contact
   if m in (4,6,7):r[:,a,0]=ru[:,GAME[a]]
   if m in (5,6,7):r[:,a,1]=rv[:,GAME[a]]
 deltaW=p[:,:,None]*(H-b0[:,None,:])+((1-org[:,None])-p)[:,:,None]*r*(S-b0[:,None,:])
 value=deltaW.sum(-1)-PRICE;value[:,0]=0
 return dict(uv=uv,items=it,zu=zu,zv=zv,g=g,su=su,sv=sv,b0=b0,best=best,ov=ov,org=org,bar=bar,iu=iu,iv=iv,hu=hu,hv=hv,fu=fu,fv=fv,FX=FX,H=H,S=S,p=p,r=r,accept=accept,base=base,org_h=org_h,delta=deltaW,value=value,tries=tries,world=world)

def log_actions(W,repeats,seed):
 rng=np.random.default_rng(seed);n=len(W['uv']);row=np.repeat(np.arange(n),repeats);a=rng.integers(len(MODES),size=len(row));m=MODES[a]
 organic=rng.random(len(row))<W['org'][row]
 # conditional event probabilities yield exactly p = (1-organic_rate)*conditional joint probability
 joint=(~organic)&(rng.random(len(row))<W['p'][row,a]/np.maximum(1-W['org'][row],1e-8))
 click=(rng.random((len(row),2))<W['r'][row,a]) & (~organic&~joint)[:,None]
 outcome=np.where(organic[:,None],W['org_h'][row],W['b0'][row])
 outcome=np.where(joint[:,None],W['H'][row,a],outcome)
 outcome=np.where(click,W['S'][row,a],outcome)
 y=outcome.sum(1)+rng.normal(0,.025,len(row))
 utility=W['H'][row,a]+rng.normal(0,.015,(len(row),2))
 utility[~joint]=np.nan # no post-play feedback without play
 return dict(row=row,action=a,mode=m,X=W['FX'][row,a],y=y,joint=joint.astype('f'),utility=utility,propensity=np.full(len(row),1/len(MODES)))

def reg(seed,n=150):return XGBRegressor(n_estimators=n,max_depth=4,learning_rate=.06,n_jobs=2,tree_method='hist',random_state=seed,reg_lambda=3,min_child_weight=5)
def clf(seed,n):return XGBClassifier(n_estimators=n,max_depth=4,learning_rate=.06,n_jobs=2,tree_method='hist',random_state=seed,reg_lambda=3,min_child_weight=5,eval_metric='logloss')
def fit_models(train,val,lt,lv,seed):
 take=lt['joint'].astype(bool);row=lt['row'][take];gg=GAME[lt['action'][take]]
 if len(row)<20: # zero-overlap world cannot identify experience; conservative known solo fallback
  u=None;fixed=None
 else:
  UX=np.concatenate([train['fu'][row,gg],train['fv'][row,gg]],0);UY=lt['utility'][take].T.reshape(-1)
  u=reg(seed);u.fit(UX,UY)
  # fixed partner gain has no item input; directional role only, same available joint labels
  PX=np.concatenate([np.c_[train['zu'][row],train['zv'][row]],np.c_[train['zv'][row],train['zu'][row]]]);SY=np.r_[train['su'][row,gg],train['sv'][row,gg]]
  fixed=reg(seed,100);fixed.fit(PX,UY-SY)
 sel=lt['mode']>=4;vsel=lv['mode']>=4;scores=[];models=[]
 if len(np.unique(lt['joint'][sel]))<2:
  j=None;chosen=0
 else:
  for ne in (100,200):
   model=clf(seed,ne);model.fit(lt['X'][sel],lt['joint'][sel]);pred=model.predict_proba(lv['X'][vsel])[:,1];scores.append(float(log_loss(lv['joint'][vsel],pred,labels=[0,1])));models.append(model)
  chosen=int(np.argmin(scores));j=models[chosen]
 direct=reg(seed,200);direct.fit(lt['X'],lt['y'])
 return dict(utility=u,fixed=fixed,joint=j,direct=direct,selection={'joint_validation_logloss':scores,'joint_trees':0 if j is None else (100,200)[chosen],'joint_utility_feedback_count':int(take.sum())})

def predict(W,models):
 n,K=W['su'].shape;M=len(MODES)
 if models['utility'] is None:hu=W['su'].copy();hv=W['sv'].copy()
 else:
  hu=models['utility'].predict(W['fu'].reshape(-1,W['fu'].shape[-1])).reshape(n,K);hv=models['utility'].predict(W['fv'].reshape(-1,W['fv'].shape[-1])).reshape(n,K)
 hu=np.clip(hu,0,1);hv=np.clip(hv,0,1);H=np.stack([hu[:,GAME],hv[:,GAME]],-1)
 ph=np.zeros((n,M));tar=MODES>=4
 if models['joint'] is not None:ph[:,tar]=models['joint'].predict_proba(W['FX'][:,tar].reshape(-1,W['FX'].shape[-1]))[:,1].reshape(n,-1)
 ph=np.minimum(ph,(1-W['org'][:,None])*W['ov'][:,None]);ph[:,~tar]=0
 # Direct response to candidate cards is treated as calibrated pre-action input in this prototype;
 # it is the same assumed calibration available to all learned methods, not a learned real response.
 D=ph[:,:,None]*(H-W['b0'][:,None,:])+((1-W['org'][:,None])-ph)[:,:,None]*W['r']*(W['S']-W['b0'][:,None,:])
 val=D.sum(-1)-PRICE;val[:,0]=0
 raw=models['direct'].predict(W['FX'].reshape(-1,W['FX'].shape[-1])).reshape(n,M)
 direct=raw-raw[:,0,None]-PRICE;direct[:,0]=0
 # Fair comparisons: identical feasible action universe, same resource solver.
 pure=np.full_like(val,-np.inf);pure[:,:4]=val[:,:4]
 def staticscore(Hscore):
  q=pure.copy();q[:,MODES==7]=Hscore[:,GAME[MODES==7]]-PRICE[MODES==7];return q
 average=staticscore((W['su']+W['sv'])/2)
 least=staticscore(np.minimum(W['su'],W['sv']))
 if models['fixed'] is None:fh=(W['su']+W['sv'])/2
 else:
  du=models['fixed'].predict(np.c_[W['zu'],W['zv']]);dv=models['fixed'].predict(np.c_[W['zv'],W['zu']]);fh=(W['su']+W['sv']+du[:,None]+dv[:,None])/2
 fixed=staticscore(fh)
 # SVGIC-inspired pair/item/asymmetric social utility, NOT original solver reproduction.
 social=staticscore(((W['su']+W['sv'])+np.maximum(hu-W['su'],0)+np.maximum(hv-W['sv'],0))/2)
 qresp=val.copy();qresp[:,tar]=(ph[:,tar]*(H[:,tar].sum(-1)))-PRICE[tar] # activity total, ignores baseline difference and fallback
 safe=val.copy();allowed=((H.min(-1)>=CFG['utility_floor']) & (D.min(-1)>=-CFG['individual_loss_tolerance'])) | (~tar[None,:]);safe[~allowed]=-np.inf;safe[:,0]=0
 truth=W['value'];osafe=truth.copy();ok=((W['H'].min(-1)>=CFG['utility_floor'])&(W['delta'].min(-1)>=-CFG['individual_loss_tolerance']))|(~tar[None,:]);osafe[~ok]=-np.inf;osafe[:,0]=0
 return dict(independent=pure,group_average=average,least_misery=least,fixed_friend=fixed,social_utility=social,response_aware=qresp,proposed_safe=safe,proposed_no_guard=val,direct_outcome=direct,oracle_safe=osafe,oracle_unconstrained=truth),dict(hu=hu,hv=hv,p=ph,D=D,direct_raw=raw)

def evaluate(W,values,seed,world,out,preds,testlog):
 rows=[];sessions=[];decision_arrays={};n=len(W['uv']);bs=CFG['session_pairs'];B=CFG['exposure_budget_per_session'];t=time.perf_counter()
 for name,v in values.items():
  aa=[]
  for start in range(0,n,bs):
   end=min(n,start+bs);a=budget_dp(v[start:end],round(B*(end-start)/bs));ii=np.arange(start,end);assert COST[a].sum()<=round(B*(end-start)/bs)
   # exact expected outcomes, common worlds; no simulator draws used for policy selection
   net=W['value'][ii,a];j=W['p'][ii,a];h=((W['H'][ii,a].min(1)<CFG['utility_floor'])).astype(float)*j
   d=W['delta'][ii,a];mode=MODES[a]
   sessions.append(dict(seed=seed,world=world,policy=name,session=start//bs,net_gain=float(net.sum()),new_joint=float(j.sum()),harmful_joint=float(h.sum()),negative_recipient_delta=float((np.maximum(-d,0)).sum()),linked=int((mode==7).sum()),unlinked=int((mode==6).sum()),single_invite=int(np.isin(mode,[4,5]).sum()),personal=int(np.isin(mode,[1,2,3]).sum()),abstain=int((mode==0).sum()),exposures=int(COST[a].sum())))
   aa.extend(a)
  decision_arrays[name]=np.array(aa)
 ss=pd.DataFrame(sessions)
 for name,g in ss.groupby('policy',sort=False):
  rows.append(dict(seed=seed,world=world,policy=name,n_pairs=n,n_sessions=len(g),mean_net_gain_per_pair=g.net_gain.sum()/n,extra_joint_per_100_pairs=g.new_joint.sum()/n*100,harmful_joint_per_100_pairs=g.harmful_joint.sum()/n*100,negative_recipient_delta_per_pair=g.negative_recipient_delta.sum()/n,linked_pair_pct=g.linked.sum()/n*100,unlinked_pair_pct=g.unlinked.sum()/n*100,personal_pair_pct=g.personal.sum()/n*100,single_invite_pair_pct=g.single_invite.sum()/n*100,abstain_pair_pct=g.abstain.sum()/n*100,budget_utilization=g.exposures.sum()/(len(g)*B)))
 ss.to_csv(out/'sessions.csv',index=False);pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
 np.savez_compressed(out/'decisions.npz',**decision_arrays,uv=W['uv'],items=W['items'],true_values=W['value'],true_joint=W['p'],true_delta=W['delta'],true_H=W['H'])
 # Held-out known-propensity DR diagnostic; no clipping. Scores for constrained policies
 # depend on peers in the session but random logging is independent across non-overlapping pairs.
 ri=testlog['row'];logged=testlog['action'];prop=testlog['propensity'];obs=testlog['y'];q=preds['direct_raw'];ope=[]
 for name in ['independent','social_utility','proposed_safe','direct_outcome']:
  chosen=decision_arrays[name][ri];match=logged==chosen;control=logged==0
  dm=q[ri,chosen]-q[ri,0]-PRICE[chosen]
  dr=dm+match/prop*(obs-q[ri,logged])-control/prop*(obs-q[ri,0])
  ips=match/prop*obs-control/prop*obs-PRICE[chosen]
  truth=float(W['value'][np.arange(n),decision_arrays[name]].mean())
  ope.append(dict(seed=seed,world=world,policy=name,truth_expected_net_gain=truth,DR=float(dr.mean()),IPS=float(ips.mean()),DM=float(dm.mean()),n_logged=len(ri),matched=int(match.sum()),control=int(control.sum()),max_inverse_propensity=float(1/prop.min())))
 pd.DataFrame(ope).to_csv(out/'ope.csv',index=False)
 errors={'utility_MAE':float((np.abs(preds['hu']-W['hu']).mean()+np.abs(preds['hv']-W['hv']).mean())/2),'true_vs_pred_joint_RMSE':float(np.sqrt(np.mean((preds['p']-W['p'])**2))),'p_predict_vs_logged_brier':float(np.mean((preds['p'][ri,logged]-testlog['joint'])**2)),'evaluation_seconds':time.perf_counter()-t}
 (out/'predictive_metrics.json').write_text(json.dumps(errors,indent=2));return rows

def run(seed,world):
 start=time.perf_counter();out=ROOT/'results'/f'{world}_s{seed}';out.mkdir(exist_ok=True,parents=True);D=SteamInputs();tr,va,te=D.partitions(seed)
 assert not set(tr)&set(te);assert not set(tr)&set(va)
 Wtr=make_world(D,tr,CFG['train_pairs'],seed,world,'train');Wv=make_world(D,va,CFG['validation_pairs'],seed,world,'val');Wt=make_world(D,te,CFG['test_pairs'],seed,world,'test')
 lt=log_actions(Wtr,CFG['train_logged_actions_per_pair'],seed+100);lv=log_actions(Wv,1,seed+200);ltest=log_actions(Wt,CFG['test_logged_actions_per_pair'],seed+300)
 t=time.perf_counter();models=fit_models(Wtr,Wv,lt,lv,seed);train_sec=time.perf_counter()-t
 joblib.dump(models,out/'models.joblib');modelsha=digest(out/'models.joblib')
 frozen={'protocol_sha256':digest(ROOT/'configs/protocol.json'),'model_sha256':modelsha,'seed':seed,'world':world,'test_used_for_training':False,'selection':models['selection'],'train_logged_actions':len(lt['y']),'validation_logged_actions':len(lv['y'])};(out/'frozen_before_test.json').write_text(json.dumps(frozen,indent=2))
 values,preds=predict(Wt,models);evaluate(Wt,values,seed,world,out,preds,ltest)
 # Store actual logged observations, no full potential outcome table in training data.
 np.savez_compressed(out/'train_log.npz',users=Wtr['uv'][lt['row']],games=Wtr['items'][lt['row'],GAME[lt['action']]],action=lt['action'],propensity=lt['propensity'],joint=lt['joint'],observed_reward=lt['y'],joint_experience_feedback=lt['utility'])
 assert modelsha==digest(out/'models.joblib')
 resource_record=dict(seed=seed,world=world,train_seconds=train_sec,total_seconds=time.perf_counter()-start,peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,GPU_VRAM='NOT_MEASURED_CPU_ONLY',protocol_sha256=frozen['protocol_sha256'])
 (out/'resource.json').write_text(json.dumps(resource_record,indent=2));print(json.dumps(resource_record),flush=True)
 if world=='coordination_high':
  for shift in ('no_social','nonlinear_shift'):
   wd=make_world(D,te,CFG['test_pairs'],seed,shift,'shift');ld=log_actions(wd,4,seed+400);vs,pr=predict(wd,models);p=out/f'shift_{shift}';p.mkdir(exist_ok=True);evaluate(wd,vs,seed,f'coordination_to_{shift}',p,pr,ld)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=17);p.add_argument('--world',default='heterogeneous',choices=CFG['worlds']);a=p.parse_args();run(a.seed,a.world)
