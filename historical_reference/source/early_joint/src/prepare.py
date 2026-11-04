"""Read authorized cached Steam data; do not infer friendship or joint sessions."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,time,resource,sys
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 t=time.perf_counter();d=ROOT/'data';old=d/'legacy/data'
 E=np.load(d/'legacy/results/teachers/lightgcn_s17_c1/embeddings.npz');U=E['user'];V=E['item'];ids=np.load(old/'warm_item_ids.npy')
 cat=pd.read_csv(old/'catalog.csv').set_index('game_id').loc[ids].reset_index()
 tags=[set(str(x).split(' | ')) for x in cat.tags]
 coop=np.array([bool(x & {'co-op','online co-op','local co-op','cooperative'}) for x in tags]);ci=np.flatnonzero(coop)
 fullids=np.load(d/'items.npy');mp={int(x):i for i,x in enumerate(fullids)}
 owned=sparse.load_npz(d/'ownership.npz')[:,[mp[int(x)] for x in ids]].tocsr();G=sparse.load_npz(old/'graph_train.npz').tocsr()
 assert G.shape==owned.shape== (len(U),len(V)); assert G.multiply(owned).nnz==G.nnz
 OC=owned[:,ci].tocsr();eligible=np.flatnonzero((np.diff(OC.indptr)>=12)&(np.diff(G.indptr)>=5))
 # Real-data replay only. No satisfaction/acceptance interpretation.
 truth=sparse.load_npz(old/'warm_test.npz');rec=[];nd=[];n=0
 discount=1/np.log2(np.arange(2,22));alltops=[];us=[]
 for lo in range(0,len(U),128):
  scores=U[lo:lo+128]@V.T
  rows,cols=G[lo:lo+128].nonzero();scores[rows,cols]=-np.inf
  tops=np.argsort(-scores,axis=1,kind='stable')[:,:20]
  for j,tp in enumerate(tops):
   gt=truth[lo+j].indices
   if len(gt):
    hits=np.isin(tp,gt);rec.append(hits.sum()/len(gt));nd.append((hits*discount).sum()/discount[:min(20,len(gt))].sum());us.append(lo+j);alltops.append(tp)
 # Content/user transforms fit to observed training graph embeddings only; no cold or test labels.
 rng=np.random.default_rng(20261031);R=rng.normal(size=(64,6));Z=U@R;Z=np.tanh((Z-Z.mean(0))/(Z.std(0)+1e-6)).astype('f')
 C=np.load(old/'warm_content.npy');R2=rng.normal(size=(C.shape[1],6));GC=C@R2;GC=np.tanh((GC-GC.mean(0))/(GC.std(0)+1e-6)).astype('f')
 # Item scores rank to [0,1] within each user's eligible owned cooperative games.
 raw=U@V[ci].T;qs=np.quantile(raw,[.1,.9],axis=1).T
 scores=np.clip((raw-qs[:,0,None])/(qs[:,1,None]-qs[:,0,None]+1e-6),0,1)
 S=(.28+.40*scores).astype('f') # explicitly assumed simulator solo experience scale, NOT empirical probability
 np.savez_compressed(d/'real_features.npz',U=U,V=V,coop_idx=ci,user_context=Z,game_context=GC[ci],solo_proxy=S,eligible=eligible,item_ids=ids,coop_item_ids=ids[ci])
 sparse.save_npz(d/'coop_owned.npz',OC)
 cat.to_csv(d/'warm_catalog.csv',index=False)
 np.savez_compressed(ROOT/'results/real_personal_replay.npz',users=us,top20=np.array(alltops),recall=rec,ndcg=nd)
 audit={'status':'ACTUALLY_READ','users':len(U),'warm_items':len(V),'graph_train_edges':G.nnz,'ownership_edges_full':sparse.load_npz(d/'ownership.npz').nnz,'warm_ownership_edges':owned.nnz,'cooperative_tagged_warm_items':int(coop.sum()),'cooperative_owned_edges':OC.nnz,'eligible_users':len(eligible),'cold_labels_used':False,'real_friendships_available':False,'real_joint_session_ids_available':False,'exposure_logs_available':False,'directional_satisfaction_available':False,'availability_available':False,'cooperative_tag_caveat':'metadata proxy, not proof of current multiplayer availability','solo_proxy_is_synthetic_calibration':True,'personal_replay':{'n_users':len(rec),'recall20':float(np.mean(rec)),'ndcg20':float(np.mean(nd))},'inputs':{str(p.relative_to(ROOT)):sha(p) for p in [d/'ownership.npz',old/'graph_train.npz',old/'warm_test.npz',old/'catalog.csv',d/'legacy/results/teachers/lightgcn_s17_c1/embeddings.npz']},'seconds':time.perf_counter()-t,'peak_rss_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
 (ROOT/'results/data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2));print(json.dumps(audit,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
