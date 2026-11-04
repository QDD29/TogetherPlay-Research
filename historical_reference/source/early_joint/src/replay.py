"""Read-only deterministic replay of one saved model on real-feature, simulated test contexts."""
from experiment import *
import threading,psutil

def main():
 t=time.perf_counter();samples=[];stop=threading.Event();proc=psutil.Process()
 def monitor():
  while not stop.is_set():samples.append(proc.memory_info().rss);stop.wait(.01)
 th=threading.Thread(target=monitor,daemon=True);th.start()
 D=SteamInputs();_,_,te=D.partitions(17);W=make_world(D,te,1600,17,'heterogeneous','test');p=ROOT/'results/heterogeneous_s17';m=joblib.load(p/'models.joblib');vs,_=predict(W,m);saved=np.load(p/'decisions.npz');counts={};err={}
 for name in CFG['algorithms']:
  a=np.concatenate([budget_dp(vs[name][i:i+16],24) for i in range(0,1600,16)]);assert np.array_equal(a,saved[name]),name;counts[name]=len(a)
 assert np.array_equal(W['value'],saved['true_values'])
 # Candidate feasibility independent recheck
 for uv,items in zip(W['uv'],W['items']):
  assert np.isin(items,D.own[uv[0]].indices).all() and np.isin(items,D.own[uv[1]].indices).all()
 stop.set();th.join();result={'status':'PASS','counts':counts,'identical_decisions':sum(counts.values()),'candidate_ownership_checks':3200,'generated_world_values_exact_equal':True,'seconds':time.perf_counter()-t,'sampled_peak_MiB':max(samples)/2**20,'process_highwater_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'VRAM':'NOT_MEASURED_CPU_ONLY','model_sha256':digest(p/'models.joblib')}
 (ROOT/'results/portable_replay.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
