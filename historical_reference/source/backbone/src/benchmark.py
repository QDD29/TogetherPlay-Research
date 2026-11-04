# Historical setup helper retained for provenance. Use run_scheduler.py and benchmark_costs.py for the final study.
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import torch,scipy.sparse as sp,time,json,resource
from backbones import Backbone,normalized_graph
torch.set_num_threads(2)
x=sp.load_npz('/mnt/data/cold_backbone_study/previous/steam_colditem_feasibility/data/warm_interactions.npz').tocsr();a=normalized_graph(x);rows,ps=x.nonzero()
for kind in ['mf','lightgcn','xsimgcl','dimcl']:
 torch.manual_seed(17);m=Backbone(*x.shape,a,kind=kind);opt=torch.optim.Adam(m.parameters(),lr=.003);times=[]
 for t in range(3):
  users=torch.from_numpy(rows[t*16384:(t+1)*16384].astype('int64'));pos=torch.from_numpy(ps[t*16384:(t+1)*16384].astype('int64'));neg=torch.randint(x.shape[1],(len(pos),));start=time.perf_counter()
  opt.zero_grad(set_to_none=True);loss,rec,cl=m.objective(users,pos,neg);loss.backward();opt.step();times.append(time.perf_counter()-start)
 print(kind,times,float(loss.detach()),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
