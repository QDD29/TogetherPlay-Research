import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,time,json
import torch,numpy as np,scipy.sparse as sp
from common import *
from backbones import Backbone,normalized_graph

ap=argparse.ArgumentParser();ap.add_argument('--kind',required=True);ar=ap.parse_args();kind=ar.kind
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(2987)
ci=json.loads((ROOT/f'results/selections/{kind}.json').read_text())['selected_config'];tag=f'{kind}_s17_c{ci}'
with Meter() as met:
 x=sp.load_npz(ROOT/'data/graph_train.npz').tocsr();adj=normalized_graph(x);ck=torch.load(ROOT/f'results/teachers/{tag}/checkpoint.pt',weights_only=True,map_location='cpu');cfg=ck['teacher_config'];hp=ck['hp']
 m=Backbone(*x.shape,adj,kind=kind,dim=cfg['dim'],layers=cfg['layers'],eps=cfg['eps'],temp=cfg['temp'],cl_weight=hp['cl_weight'],cl_cap=cfg['cl_max_distinct_nodes_per_side']);load=m.load_state_dict(ck['state_dict'],strict=False);assert load.missing_keys==['adj'] and not load.unexpected_keys
 opt=torch.optim.Adam(m.parameters(),lr=hp['lr']);rng=np.random.default_rng(930918);rr=np.repeat(np.arange(x.shape[0],dtype=np.int64),np.diff(x.indptr));pp=x.indices.astype(np.int64);keys=rr*x.shape[1]+pp
 times=[]
 for step in range(7):
  ids=rng.integers(len(pp),size=cfg['batch_size']);uu=rr[ids];p=pp[ids];n=rng.integers(x.shape[1],size=len(p))
  while True:
   q=uu*x.shape[1]+n;ix=np.searchsorted(keys,q);bad=keys[np.minimum(ix,len(keys)-1)]==q
   if not bad.any():break
   n[bad]=rng.integers(x.shape[1],size=bad.sum())
  st=time.perf_counter();opt.zero_grad(set_to_none=True);loss,_,_=m.objective(torch.from_numpy(uu),torch.from_numpy(p),torch.from_numpy(n),cfg['regularizer']);loss.backward();opt.step();t=time.perf_counter()-st
  if step>=2:times.append(t)
 with torch.no_grad():
  st=time.perf_counter();ue,ie,_=m.encode();encode=time.perf_counter()-st
record={'kind':kind,'source_tag':tag,'isolated_single_worker':True,'cpu_threads':2,'batch_size':cfg['batch_size'],'median_train_step_seconds':float(np.median(times)),'measured_train_step_seconds':times,'full_graph_encode_seconds':encode,'n_parameters':sum(p.numel() for p in m.parameters()),'resources':met.result,'scope':'Real graph and a copy of trained weights;2 warmup+5 timed optimizer steps, not a new scored model. No new test tuning.'}
dump(ROOT/f'results/isolated_cost_{kind}.json',record);print(json.dumps(record,indent=2))
