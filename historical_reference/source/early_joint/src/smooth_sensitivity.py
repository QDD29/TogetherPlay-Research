"""Post-hoc predeclared robustness run: remove clipped-proxy ties, NOT retune primary study.
All six worlds/all seeds retained, smooth proxy fixed before observing these outcomes.
"""
from experiment import *
import copy

def main():
 outroot=ROOT/'results/sensitivity';outroot.mkdir(exist_ok=True);start=time.perf_counter();D=SteamInputs();f=np.load(ROOT/'data/real_features.npz');raw=f['U']@f['V'][f['coop_idx']].T
 qs=np.quantile(raw,[.1,.5,.9],axis=1).T
 D.s=(.28+.40*expit((raw-qs[:,1,None])/(.5*(qs[:,2,None]-qs[:,0,None])+1e-6))).astype('f')
 cfg={'scope':'post-hoc robustness after tie discovery; not used for primary selection','proxy':'.28+.40*sigmoid((score-q50)/(.5*(q90-q10)+1e-6))','worlds':CFG['worlds'],'seeds':CFG['seeds'],'all_other_settings':'unchanged; new fits from train logs only'}
 (outroot/'frozen_sensitivity.json').write_text(json.dumps(cfg,indent=2))
 for world in CFG['worlds']:
  for seed in CFG['seeds']:
   st=time.perf_counter();out=outroot/f'smooth_{world}_s{seed}';out.mkdir(exist_ok=True);tr,va,te=D.partitions(seed)
   train=make_world(D,tr,6400,seed,world,'train');val=make_world(D,va,1600,seed,world,'val');test=make_world(D,te,1600,seed,world,'test')
   lt=log_actions(train,4,seed+100);lv=log_actions(val,1,seed+200);ltest=log_actions(test,4,seed+300)
   fitstart=time.perf_counter();model=fit_models(train,val,lt,lv,seed);fitseconds=time.perf_counter()-fitstart;joblib.dump(model,out/'models.joblib')
   frozen={'protocol_sha256':digest(ROOT/'configs/protocol.json'),'sensitivity_sha256':digest(outroot/'frozen_sensitivity.json'),'model_sha256':digest(out/'models.joblib'),'seed':seed,'world':f'smooth_{world}','test_used_for_training':False,'selection':model['selection']};(out/'frozen_before_test.json').write_text(json.dumps(frozen,indent=2))
   values,pr=predict(test,model);evaluate(test,values,seed,f'smooth_{world}',out,pr,ltest)
   np.savez_compressed(out/'train_log.npz',users=train['uv'][lt['row']],action=lt['action'],propensity=lt['propensity'],joint=lt['joint'],observed_reward=lt['y'],joint_experience_feedback=lt['utility'])
   (out/'resource.json').write_text(json.dumps({'seed':seed,'world':f'smooth_{world}','train_seconds':fitseconds,'total_seconds':time.perf_counter()-st,'peak_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'GPU_VRAM':'NOT_MEASURED_CPU_ONLY'}))
   print(world,seed,'done',flush=True)
 (outroot/'complete.json').write_text(json.dumps({'runs':18,'wall_seconds':time.perf_counter()-start,'scope':'additional calibration sensitivity; primary results preserved'},indent=2))
if __name__=='__main__':main()
