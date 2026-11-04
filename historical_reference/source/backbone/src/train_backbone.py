import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse,time,json,copy
import numpy as np,scipy.sparse as sp,torch
from common import *
from backbones import Backbone,normalized_graph

def run(kind,seed,config_index,stage):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    protocol=json.loads((ROOT/'protocol.json').read_text());cfg=protocol['teacher'];hp=protocol['pilot_configs'][kind][config_index]
    tag=f'{kind}_s{seed}_c{config_index}';out=ROOT/'results/teachers'/tag;out.mkdir(parents=True,exist_ok=True)
    if (out/'finished.json').exists():print('EXISTS',tag);return
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    with Meter() as meter:
        x=sp.load_npz(ROOT/'data/graph_train.npz').tocsr();val=sp.load_npz(ROOT/'data/warm_validation.npz').tocsr();users=np.flatnonzero(np.diff(val.indptr)>0)
        rows=np.repeat(np.arange(x.shape[0],dtype=np.int64),np.diff(x.indptr));pos=x.indices.astype(np.int64);keys=rows*x.shape[1]+pos
        assert (keys[1:]>keys[:-1]).all();a=normalized_graph(x)
        model=Backbone(*x.shape,a,kind=kind,dim=cfg['dim'],layers=cfg['layers'],eps=cfg['eps'],temp=cfg['temp'],cl_weight=hp['cl_weight'],cl_cap=cfg['cl_max_distinct_nodes_per_side'])
        opt=torch.optim.Adam(model.parameters(),lr=hp['lr']);best=-1;best_state=None;log=[];val_log=[]
        for epoch in range(1,cfg['epochs']+1):
            tic=time.perf_counter();model.train();neg=rng.integers(x.shape[1],size=len(pos),dtype=np.int64)
            while True:
                q=rows*x.shape[1]+neg;idx=np.searchsorted(keys,q);bad=keys[np.minimum(idx,len(keys)-1)]==q
                if not bad.any():break
                neg[bad]=rng.integers(x.shape[1],size=int(bad.sum()))
            order=rng.permutation(len(pos));losses=[];ranks=[];cls=[]
            for st in range(0,len(order),cfg['batch_size']):
                ix=order[st:st+cfg['batch_size']];u=torch.from_numpy(rows[ix]);p=torch.from_numpy(pos[ix]);n=torch.from_numpy(neg[ix])
                opt.zero_grad(set_to_none=True);loss,rank,cl=model.objective(u,p,n,reg=cfg['regularizer'])
                if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss {tag}/{epoch}')
                loss.backward()
                if not all(torch.isfinite(v.grad).all().item() for v in model.parameters() if v.grad is not None):raise RuntimeError('Nonfinite gradient')
                opt.step();losses.append(float(loss.detach()));ranks.append(float(rank));cls.append(float(cl))
            rec={'epoch':epoch,'loss':float(np.mean(losses)),'bpr':float(np.mean(ranks)),'cl':float(np.mean(cls)),'train_seconds':time.perf_counter()-tic}
            log.append(rec)
            if epoch in cfg['evaluation_epochs']:
                model.eval()
                with torch.no_grad():ue,ie,_=model.encode();ue=ue.numpy();ie=ie.numpy()
                metrics=evaluate_vectors(ue,ie,val,users,seen=x);metrics['epoch']=epoch;val_log.append(metrics);rec['warm_val_ndcg20']=metrics['ndcg20'];rec['warm_val_recall20']=metrics['recall20']
                if metrics['ndcg20']>best:
                    best=metrics['ndcg20'];best_epoch=epoch;best_state={k:v.detach().clone() for k,v in model.state_dict().items() if k!='adj'};best_u=ue.copy();best_i=ie.copy()
            print(json.dumps({'run':tag,**rec}),flush=True)
            dump(out/'progress.json',{'last':rec,'best_val_ndcg':best})
        scale=float(np.max(np.abs(best_i)));assert scale>0
        np.savez_compressed(out/'embeddings.npz',user=best_u*scale,item=best_i/scale,scale=scale)
        torch.save({'state_dict':best_state,'kind':kind,'seed':seed,'config_index':config_index,'hp':hp,'teacher_config':cfg,'best_epoch':best_epoch,'scale':scale,'shape':x.shape,'protocol_sha256':sha(ROOT/'protocol.json')},out/'checkpoint.pt')
        summary={'tag':tag,'kind':kind,'seed':seed,'config_index':config_index,'stage':stage,'hp':hp,'best_epoch':best_epoch,'best_warm_val_ndcg20':best,'best_warm_val_metrics':val_log[cfg['evaluation_epochs'].index(best_epoch)],'log':log,'validation':val_log,'parameters':sum(p.numel() for p in model.parameters()),'train_edges':x.nnz,'epochs_run':cfg['epochs'],'updates':len(range(0,len(pos),cfg['batch_size']))*cfg['epochs'],'sampled_positive_events':x.nnz*cfg['epochs'],'normalization_scale':scale,'graph_train_sha256':sha(ROOT/'data/graph_train.npz'),'protocol_sha256':sha(ROOT/'protocol.json')}
    summary['resources']=meter.result;dump(out/'finished.json',summary);print('FINISHED',tag,meter.result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--config',type=int,required=True);p.add_argument('--stage',default='pilot');a=p.parse_args();run(a.kind,a.seed,a.config,a.stage)
