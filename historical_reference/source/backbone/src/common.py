from pathlib import Path
import os,json,time,threading,resource,hashlib
import numpy as np,scipy.sparse as sp,psutil
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'previous/steam_colditem_feasibility'
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
class Meter:
    def __init__(self):self.stop=threading.Event();self.start=time.perf_counter();self.peak=0
    def sample(self):
        p=psutil.Process()
        while not self.stop.is_set():self.peak=max(self.peak,p.memory_info().rss);self.stop.wait(.01)
    def __enter__(self):self.t=threading.Thread(target=self.sample,daemon=True);self.t.start();return self
    def __exit__(self,*_):
        self.stop.set();self.t.join();self.result={'elapsed_seconds':time.perf_counter()-self.start,'peak_RSS_MiB':max(self.peak,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)/2**20,'sampled_RSS_MiB':self.peak/2**20,'process_HWM_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'pid':os.getpid()}

def metrics_from_top(top,y):
    r=np.arange(y.shape[0])[:,None]
    h=y[r,top];hits=(h.toarray() if sp.issparse(h) else np.asarray(h)).astype(float)
    n=np.diff(y.indptr);k=top.shape[1];disc=1/np.log2(np.arange(2,k+2));idcg=np.cumsum(disc)[np.minimum(n,k)-1]
    assert (n>0).all()
    return {'recall':hits.sum(1)/n,'ndcg':(hits*disc).sum(1)/idcg,'hits':hits.sum(1),'counts':n,'precision':hits.mean(1)}

def rank_scores(scores,k=20):
    # Deterministic score-descending, item-index-ascending ranking.
    return np.argsort(-scores,axis=1,kind='stable')[:,:k]

def evaluate_vectors(uv,iv,truth,users,seen=None,save=None):
    parts=[]
    for st in range(0,len(users),256):
        us=users[st:st+256];s=uv[us]@iv.T
        if seen is not None:
            r,c=seen[us].nonzero();s[r,c]=-np.inf
        parts.append(rank_scores(s))
    top=np.concatenate(parts);y=truth[users].tocsr();met=metrics_from_top(top,y)
    summary={'n_users':len(users),'n_items':truth.shape[1],'n_targets':y.nnz,'recall20':float(met['recall'].mean()),'ndcg20':float(met['ndcg'].mean()),'precision20':float(met['precision'].mean()),'catalog_coverage':float(len(np.unique(top))/truth.shape[1])}
    hh=y[np.arange(len(users))[:,None],top];hh=hh.toarray() if sp.issparse(hh) else np.asarray(hh)
    item_hits=np.bincount(top.ravel(),weights=hh.ravel(),minlength=y.shape[1]);item_n=np.asarray(y.sum(0)).ravel();m=item_n>0
    summary['item_macro_recall']=float((item_hits[m]/item_n[m]).mean())
    if save is not None:np.savez_compressed(save,users=users,top=top,**met)
    return summary
