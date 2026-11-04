from __future__ import annotations
import time, resource
import numpy as np, pandas as pd, torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from .data import Dataset
from .common import ROOT, dump_json, seed_everything, sha256

def normalized_graph(d):
    r,c=d.train.nonzero();c=c+d.n_users
    rows=np.r_[r,c];cols=np.r_[c,r];n=d.n_users+d.n_games
    degree=np.bincount(rows,minlength=n).astype(np.float32)
    values=1/np.sqrt(np.maximum(degree[rows]*degree[cols],1))
    coo=sparse.coo_matrix((values,(rows,cols)),shape=(n,n)).tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(coo.indptr.astype(np.int64)),torch.from_numpy(coo.indices.astype(np.int64)),torch.from_numpy(coo.data),size=coo.shape)

class LightGCN(torch.nn.Module):
    def __init__(self,n,dim=32,layers=2):
        super().__init__();self.embedding=torch.nn.Embedding(n,dim);torch.nn.init.normal_(self.embedding.weight,std=.1);self.layers=layers
    def forward(self,graph):
        x=self.embedding.weight;out=x
        for _ in range(self.layers):x=torch.sparse.mm(graph,x);out=out+x
        return out/(self.layers+1)

def ranking(d,score_fn,split=2,users=None):
    users=np.arange(d.n_users) if users is None else np.asarray(users)
    mask=d.split==split;truth=sparse.csr_matrix((np.ones(mask.sum()),(d.row[mask],d.game[mask])),shape=d.shape)
    rows=[];discount=1/np.log2(np.arange(2,22))
    excluded=(d.split==1)|((d.split==2)&(split==3))
    ex=sparse.csr_matrix((np.ones(excluded.sum()),(d.row[excluded],d.game[excluded])),shape=d.shape)
    for pos in range(0,len(users),64):
        us=users[pos:pos+64]; scores=np.asarray(score_fn(us),np.float32)
        allowed=d.owned[us].toarray().astype(bool)
        allowed &= ~ex[us].toarray().astype(bool)
        scores[~allowed]=-np.inf
        # stable game-index ties for all methods
        order=np.argsort(-scores,axis=1,kind='stable')[:,:20]
        for j,u in enumerate(us):
            targets=truth.indices[truth.indptr[u]:truth.indptr[u+1]]
            if not len(targets):continue
            hit=np.isin(order[j],targets)&np.isfinite(scores[j,order[j]])
            rows.append((int(u),float(hit.sum()/len(targets)),float(np.dot(hit,discount[:len(hit)])/discount[:min(20,len(targets))].sum())))
    a=np.asarray(rows)
    return {'recall20':float(a[:,1].mean()),'ndcg20':float(a[:,2].mean()),'users':len(rows)},rows

def train_backbone(config):
    seed_everything(config['seed'],config['threads']);d=Dataset();g=normalized_graph(d)
    out=ROOT/'checkpoints'/'backbone';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(config['seed']);val_users=np.sort(rng.choice(d.n_users,min(768,d.n_users),replace=False))
    r,c=d.train.nonzero();hist=[];trials=[];global_best=-np.inf;best_export=None
    for lr in config['backbone']['learning_rates']:
        seed_everything(config['seed'],config['threads']);rng=np.random.default_rng(config['seed'])
        model=LightGCN(d.n_users+d.n_games,config['backbone']['dim'],2);opt=torch.optim.Adam(model.parameters(),lr=lr)
        start=time.perf_counter();best=-np.inf;best_state=None;best_epoch=0
        for ep in range(1,config['backbone']['epochs']+1):
            model.train();idx=rng.integers(len(r),size=config['backbone']['samples_per_epoch']);u=r[idx];p=c[idx]
            neg=rng.integers(d.n_games,size=len(u),dtype=np.int32)
            # Sample negatives outside the known owned collection; no heldout positive ever becomes a negative.
            bad=np.asarray(d.owned[u,neg]).ravel()>0
            while bad.any():
                neg[bad]=rng.integers(d.n_games,size=bad.sum());bad=np.asarray(d.owned[u,neg]).ravel()>0
            u=torch.from_numpy(u.astype(np.int64));p=torch.from_numpy(p.astype(np.int64)+d.n_users);n=torch.from_numpy(neg.astype(np.int64)+d.n_users)
            opt.zero_grad();e=model(g);diff=(e[u]*(e[p]-e[n])).sum(1)
            reg=(model.embedding(u).square().sum()+model.embedding(p).square().sum()+model.embedding(n).square().sum())/len(u)
            loss=torch.nn.functional.softplus(-diff).mean()+1e-5*reg;loss.backward();opt.step()
            rec={'lr':lr,'epoch':ep,'loss':float(loss.detach()),'elapsed_seconds':time.perf_counter()-start}
            if ep%config['backbone']['eval_every']==0 or ep==config['backbone']['epochs']:
                with torch.no_grad():emb=model(g).numpy()
                metrics,_=ranking(d,lambda us:emb[us]@emb[d.n_users:].T,2,val_users);rec.update(metrics)
                if metrics['ndcg20']>best:
                    best=metrics['ndcg20'];best_state={k:v.detach().clone() for k,v in model.state_dict().items()};best_epoch=ep
                print('BACKBONE',rec,flush=True)
            hist.append(rec)
        model.load_state_dict(best_state)
        with torch.no_grad():emb=model(g).numpy()
        ck=out/f'lightgcn_lr{lr}.pt';torch.save({'state_dict':best_state,'dim':config['backbone']['dim'],'layers':2,'epoch':best_epoch,'lr':lr},ck)
        trial=dict(lr=lr,selected_epoch=best_epoch,validation_ndcg20=best,training_and_validation_seconds=time.perf_counter()-start,checkpoint=str(ck.relative_to(ROOT)))
        trials.append(trial)
        if best>global_best:global_best=best;best_export=emb.copy();selected=trial
    np.savez_compressed(out/'embeddings.npz',users=best_export[:d.n_users],games=best_export[d.n_users:])
    # Freeze selection before any personal test ranking.
    dump_json(ROOT/'audit'/'backbone_selection_frozen.json',dict(selected=selected,trials=trials,seed=config['seed'],training_edges=int(d.train.nnz),graph='positive_split=1 only'))
    pd.DataFrame(hist).to_csv(ROOT/'results'/'backbone_training.csv',index=False)
    results=[]
    for split in [2,3]:
        m,rows=ranking(d,lambda us:best_export[us]@best_export[d.n_users:].T,split)
        results.append(dict(model='LightGCN',split=split,**m));pd.DataFrame(rows,columns=['user','recall20','ndcg20']).to_csv(ROOT/'results'/f'lightgcn_ranking_split{split}.csv',index=False)
    pop=np.asarray(d.train.sum(0)).ravel().astype(np.float32)
    np.save(out/'popularity.npy',pop)
    for split in [2,3]:
        m,_=ranking(d,lambda us:np.tile(pop,(len(us),1)),split);results.append(dict(model='Popularity',split=split,**m))
    t=time.perf_counter();svd=TruncatedSVD(n_components=config['backbone']['dim'],n_iter=3,random_state=config['seed']);u=svd.fit_transform(d.train);v=svd.components_
    np.savez_compressed(out/'svd_embeddings.npz',users=u,games=v.T)
    for split in [2,3]:
        m,_=ranking(d,lambda us:u[us]@v,split);results.append(dict(model='TruncatedSVD',split=split,**m))
    pd.DataFrame(results).to_csv(ROOT/'results'/'backbone_metrics.csv',index=False)
    dump_json(ROOT/'audit'/'backbone_run.json',dict(selected=selected,models=results,svd_fit_and_evaluation_seconds=time.perf_counter()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,device='cpu',embedding_sha256=sha256(out/'embeddings.npz')))
    return results
