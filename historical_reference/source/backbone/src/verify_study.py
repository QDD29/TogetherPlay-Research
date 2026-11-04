import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from common import *
import pandas as pd

assert (ROOT/'results/evaluation_finished.json').exists()
freeze=json.loads((ROOT/'results/frozen_before_test.json').read_text());assert sha(ROOT/'protocol.json')==freeze['protocol_sha256'];assert all(sha(ROOT/k)==v for k,v in freeze['hashes'].items())
x=sp.load_npz(ROOT/'data/graph_train.npz').tocsr();truths={s:sp.load_npz(ROOT/f'data/{s}_interactions.npz').tocsr() for s in ['val','test']};truths.update(warm_val=sp.load_npz(ROOT/'data/warm_validation.npz').tocsr(),warm_test=sp.load_npz(ROOT/'data/warm_test.npz').tocsr())
rows=pd.read_csv(ROOT/'results/all_metrics.csv');nrank=0;nreplay=0;maxerr=0.;records=[]
for _,row in rows.iterrows():
 split=row['split'];kind=row['kind'];method=row['transfer'];tag=row['tag'];score=ROOT/'results/evaluation'
 key=f'{tag}__{split}' if split.startswith('warm_') or kind=='content_baseline' else f'{tag}__{method}__{split}'
 p=dict(np.load(score/f'{key}.npz'));users=p['users'];top=p['top'];truth=truths[split];discount=1./np.log2(np.arange(2,22));rs=[];ns=[]
 assert top.shape==(len(users),20);assert ((top>=0)&(top<truth.shape[1])).all();assert (np.sort(top,axis=1)[:,1:]!=np.sort(top,axis=1)[:,:-1]).all()
 for j,u in enumerate(users):
  target=truth.indices[truth.indptr[u]:truth.indptr[u+1]];truthset=set(target.tolist());hits=np.array([1.0 if int(i) in truthset else 0.0 for i in top[j]],dtype=np.float64)
  rs.append(float(hits.sum()/len(target)));ns.append(float(sum(hits*discount)/sum(discount[:min(20,len(target))])))
  if split.startswith('warm_'):assert not set(top[j]).intersection(x.indices[x.indptr[u]:x.indptr[u+1]])
 rs=np.asarray(rs);ns=np.asarray(ns);err=max(float(np.max(np.abs(rs-p['recall']))),float(np.max(np.abs(ns-p['ndcg']))),abs(rs.mean()-row['recall20']),abs(ns.mean()-row['ndcg20']));maxerr=max(maxerr,err);assert err<1e-10;nrank+=len(users)
 if split.endswith('test') and kind!='content_baseline':
  teacher=dict(np.load(ROOT/f'results/teachers/{tag}/embeddings.npz'));iv=teacher['item'] if split=='warm_test' else np.load(score/f'{key}_vectors.npy')
  for st in range(0,len(users),128):
   us=users[st:st+128];s=teacher['user'][us]@iv.T
   if split=='warm_test':r,c=x[us].nonzero();s[r,c]=-np.inf
   # Lexsort uses explicit item index as second tie criterion, independent of ranking helper.
   expected=np.array([np.lexsort((np.arange(s.shape[1]),-line))[:20] for line in s])
   assert np.array_equal(expected,top[st:st+len(us)])
  nreplay+=len(users)
 records.append({'key':key,'users':len(users),'error':err})
# Independently check secondary mixed-list metrics and legal masks.
mixed_count=0
if (ROOT/'results/mixed_summary.csv').exists():
 mixed=pd.read_csv(ROOT/'results/mixed_summary.csv');ym=sp.hstack([truths['warm_test'],truths['test']],format='csr');nw=x.shape[1]
 for _,rrr in mixed.iterrows():
  pp=dict(np.load(ROOT/f"results/mixed/{rrr['tag']}.npz"));users=pp['users'];top=pp['top'];rrs=[];nns=[];ccs=[]
  for j,u in enumerate(users):
   targets=ym.indices[ym.indptr[u]:ym.indptr[u+1]];ss=set(targets.tolist());hits=np.array([int(int(i) in ss) for i in top[j]],float);discount=1/np.log2(np.arange(2,22))
   rrs.append(hits.sum()/len(targets));nns.append((hits*discount).sum()/discount[:min(20,len(targets))].sum());nc=truths['test'].indptr[u+1]-truths['test'].indptr[u];ccs.append((hits*(top[j]>=nw)).sum()/nc)
   assert not set(top[j]).intersection(x.indices[x.indptr[u]:x.indptr[u+1]])
  err=max(np.max(np.abs(np.array(rrs)-pp['recall'])),np.max(np.abs(np.array(nns)-pp['ndcg'])),np.max(np.abs(np.array(ccs)-pp['cold_recall'])))
  assert err<1e-10;maxerr=max(maxerr,float(err));nrank+=len(users);mixed_count+=1
# File integrity and full-item isolation checks.
wi=np.load(ROOT/'data/warm_item_ids.npy');vi=np.load(ROOT/'data/val_item_ids.npy');ti=np.load(ROOT/'data/test_item_ids.npy')
assert len(set(wi)&set(vi))==len(set(wi)&set(ti))==len(set(vi)&set(ti))==0
assert len(set(wi))==len(wi)
assert (np.load(ROOT/'data/warm_reference.npy')!=np.arange(len(wi))).all()
for split in ['val','test']:
 ref=np.load(ROOT/f'data/{split}_reference.npy');assert ((ref>=0)&(ref<len(wi))).all()
dump(ROOT/'results/independent_verification.json',{'all_passed':True,'ranking_rows_independent_metrics':nrank,'scalar_recall_ndcg_checks':nrank*2,'ranking_rows_reconstructed_from_saved_embeddings':nreplay,'max_metric_error':maxerr,'runs_checked':len(records),'mixed_variants_verified':mixed_count,'configuration_and_checkpoint_hashes_unchanged':True,'whole_item_isolation':True,'notes':'Checks implementation and saved outputs, not paper reproduction, full convergence or unseen-split generalization.','records':records});print(nrank,nreplay,maxerr)
