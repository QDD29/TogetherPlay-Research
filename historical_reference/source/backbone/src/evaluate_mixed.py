import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import json,numpy as np,pandas as pd,scipy.sparse as sp
from sklearn.preprocessing import normalize
from common import *
assert (ROOT/'results/evaluation_finished.json').exists();freeze=json.loads((ROOT/'results/frozen_before_test.json').read_text());out=ROOT/'results/mixed';out.mkdir(exist_ok=True)
x=sp.load_npz(ROOT/'data/graph_train.npz').tocsr();yw=sp.load_npz(ROOT/'data/warm_test.npz').tocsr();yc=sp.load_npz(ROOT/'data/test_interactions.npz').tocsr();y=sp.hstack([yw,yc],format='csr');mask=sp.hstack([x,sp.csr_matrix(yc.shape,dtype=np.float32)],format='csr');users=np.load(ROOT/'data/test_users.npy');nw=x.shape[1];coldcounts=np.diff(yc[users].indptr);records=[]
for tag in freeze['selected_teachers']:
 tc=json.loads((ROOT/f'results/teachers/{tag}/finished.json').read_text());tea=dict(np.load(ROOT/f'results/teachers/{tag}/embeddings.npz'));cold=np.load(ROOT/f'results/evaluation/{tag}__dm_reference_residual__test_vectors.npy');vectors=np.concatenate([tea['item'],cold])
 with Meter() as met:stat=evaluate_vectors(tea['user'],vectors,y,users,seen=mask,save=out/f'{tag}.npz')
 r=dict(np.load(out/f'{tag}.npz'));top=r['top'];hit=y[users][np.arange(len(users))[:,None],top];hit=hit.toarray() if sp.issparse(hit) else np.asarray(hit);cold_hits=(hit*(top>=nw)).sum(1);cold_recall=cold_hits/coldcounts
 np.savez_compressed(out/f'{tag}.npz',**r,cold_recall=cold_recall)
 row={'tag':tag,'kind':tc['kind'],'seed':tc['seed'],**stat,'cold_recall20':float(cold_recall.mean()),'cold_slot_share':float((top>=nw).mean()),**met.result};records.append(row);print(row,flush=True)
# Content score comparison under identical masks/ground truth.
with Meter() as met:
 fw=sp.load_npz(ROOT/'data/warm_tfidf.npz').tocsr();fc=sp.load_npz(ROOT/'data/test_tfidf.npz').tocsr();fi=sp.vstack([fw,fc],format='csr');profile=normalize(x@fw);parts=[]
 for st in range(0,len(users),128):
  us=users[st:st+128];s=(profile[us]@fi.T).toarray();rr,cc=x[us].nonzero();s[rr,cc]=-np.inf;parts.append(rank_scores(s))
 top=np.concatenate(parts);yy=y[users].tocsr();arr=metrics_from_top(top,yy);h=yy[np.arange(len(users))[:,None],top];h=h.toarray() if sp.issparse(h) else np.asarray(h);cr=(h*(top>=nw)).sum(1)/coldcounts
 np.savez_compressed(out/'TFIDF_cosine.npz',users=users,top=top,**arr,cold_recall=cr)
 rec={'tag':'TFIDF_cosine','kind':'content_baseline','seed':0,'n_users':len(users),'n_items':y.shape[1],'recall20':float(arr['recall'].mean()),'ndcg20':float(arr['ndcg'].mean()),'cold_recall20':float(cr.mean()),'cold_slot_share':float((top>=nw).mean())}
rec.update(met.result);records.append(rec);pd.DataFrame(records).to_csv(ROOT/'results/mixed_summary.csv',index=False);dump(ROOT/'results/mixed_finished.json',{'variants':len(records),'users':len(users),'candidates':y.shape[1],'protocol_sha256':sha(ROOT/'protocol_mixed_diagnostic.json')})
