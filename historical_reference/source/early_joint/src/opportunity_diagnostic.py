"""Exploratory measurement of 'not good alone but good together' in simulated true experience.
No thresholds selected from test; floor .55 inherited from frozen protocol.
"""
from experiment import *
from sklearn.metrics import average_precision_score,roc_auc_score

def main():
 D=SteamInputs();rows=[];actions=[]
 for seed in CFG['seeds']:
  _,_,te=D.partitions(seed);W=make_world(D,te,1600,seed,'heterogeneous','test');m=joblib.load(ROOT/'results'/f'heterogeneous_s{seed}'/'models.joblib');v,pr=predict(W,m)
  subset=np.minimum(W['su'],W['sv'])<.55;truth=np.minimum(W['hu'],W['hv'])>=.55;y=truth[subset]
  scores={'personal_average':(W['su']+W['sv'])/2,'personal_minimum':np.minimum(W['su'],W['sv']),'ordered_joint_experience':np.minimum(pr['hu'],pr['hv'])}
  if m['fixed'] is not None:
   du=m['fixed'].predict(np.c_[W['zu'],W['zv']]);dv=m['fixed'].predict(np.c_[W['zv'],W['zu']]);scores['fixed_friend_experience']=np.minimum(W['su']+du[:,None],W['sv']+dv[:,None])
  for name,s in scores.items():rows.append(dict(seed=seed,score=name,n_candidate_pairs=int(subset.sum()),n_became_good_together=int(y.sum()),prevalence=float(y.mean()),AUPRC=float(average_precision_score(y,s[subset])),AUROC=float(roc_auc_score(y,s[subset]))))
  saved=np.load(ROOT/'results'/f'heterogeneous_s{seed}'/'decisions.npz');i=np.arange(1600)
  for name in CFG['algorithms']:
   a=saved[name];gi=GAME[a];recovered=subset[i,gi]&truth[i,gi]&(MODES[a]>=4)
   actions.append(dict(seed=seed,policy=name,expected_joint_low_solo_good_together_per100=float(np.mean(W['p'][i,a]*recovered)*100),n_pair_opportunities_selected=int(recovered.sum())))
 pd.DataFrame(rows).to_csv(ROOT/'results/opportunity_recovery.csv',index=False);pd.DataFrame(actions).to_csv(ROOT/'results/opportunity_recovery_actions.csv',index=False)
 print(pd.DataFrame(rows).groupby('score')[['AUPRC','AUROC','prevalence']].mean().to_string())
 print(pd.DataFrame(actions).groupby('policy').mean().to_string())
if __name__=='__main__':main()
