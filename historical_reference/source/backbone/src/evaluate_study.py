import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json,time
import numpy as np,pandas as pd,scipy.sparse as sp,torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from common import *
from train_transfer import inputs,make_model,predict

torch.set_num_threads(2);torch.set_num_interop_threads(1)
kinds=['mf','lightgcn','xsimgcl','dimcl'];methods=['dm_content','dm_retrieval_direct','dm_reference_residual']
for k in kinds:assert (ROOT/f'results/{k}_complete.json').exists(),f'Incomplete {k}; will not open test outcomes'
records=[];hashes={};selected=[];candidate_values={}
for k in kinds:
    ci=json.loads((ROOT/f'results/selections/{k}.json').read_text())['selected_config'];candidate_values[k]={}
    for seed in [17,29,43]:
        tag=f'{k}_s{seed}_c{ci}';selected.append(tag);td=ROOT/'results/teachers'/tag
        for f in [td/'checkpoint.pt',td/'embeddings.npz']:hashes[str(f.relative_to(ROOT))]=sha(f)
        for m in methods:
            out=ROOT/'results/transfers'/f'{tag}__{m}';r=json.loads((out/'finished.json').read_text());candidate_values[k].setdefault(m,[]).append(r['validation']['ndcg20']);hashes[str((out/'checkpoint.pt').relative_to(ROOT))]=sha(out/'checkpoint.pt')
means={k:{m:float(np.mean(v)) for m,v in d.items()} for k,d in candidate_values.items()}
residual_val_winner=max(kinds,key=lambda k:means[k]['dm_reference_residual'])
val_selected_methods={k:max(means[k],key=means[k].get) for k in kinds}
dump(ROOT/'results/frozen_before_test.json',{'time':time.time(),'protocol_sha256':sha(ROOT/'protocol.json'),'hashes':hashes,'selected_teachers':selected,'mean_validation_ndcg':means,'pretest_residual_backbone_choice':residual_val_winner,'pretest_best_transfer_per_backbone':val_selected_methods,'historical_test_previously_studied':True})
print('FROZEN',means,flush=True)
score_dir=ROOT/'results/evaluation';score_dir.mkdir(exist_ok=True);resources=[]
x=sp.load_npz(ROOT/'data/graph_train.npz').tocsr();cw=np.load(ROOT/'data/warm_content.npy')
for tag in selected:
    td=ROOT/'results/teachers'/tag;tc=json.loads((td/'finished.json').read_text());teacher=dict(np.load(td/'embeddings.npz'));kind=tc['kind'];seed=tc['seed'];u=teacher['user'];v=teacher['item']
    for split,file in [('warm_val','warm_validation'),('warm_test','warm_test')]:
        truth=sp.load_npz(ROOT/f'data/{file}.npz').tocsr();users=np.flatnonzero(np.diff(truth.indptr)>0)
        with Meter() as met:stat=evaluate_vectors(u,v,truth,users,seen=x,save=score_dir/f'{tag}__{split}.npz')
        resources.append({'stage':'warm_scoring','tag':tag,'split':split,**met.result});records.append({'kind':kind,'seed':seed,'transfer':'observed_item','split':split,'tag':tag,**stat})
        if split=='warm_val':assert abs(stat['ndcg20']-tc['best_warm_val_ndcg20'])<1e-10
    # A fixed ridge model is a diagnostic, not independently tuned against test.
    ridge=Ridge(alpha=1.,fit_intercept=True).fit(cw,v)
    for split in ['val','test']:
        truth=sp.load_npz(ROOT/f'data/{split}_interactions.npz').tocsr();users=np.load(ROOT/f'data/{split}_users.npy');c=np.load(ROOT/f'data/{split}_content.npy');ref=np.load(ROOT/f'data/{split}_reference.npy')
        for mode in ['nearest_warm_copy','ridge_content_mapping']+methods:
            key=f'{tag}__{mode}__{split}'
            with Meter() as met:
                if mode=='nearest_warm_copy':vec=v[ref]
                elif mode=='ridge_content_mapping':vec=ridge.predict(c).astype(np.float32)
                else:
                    out=ROOT/'results/transfers'/f'{tag}__{mode}';ck=torch.load(out/'checkpoint.pt',weights_only=True,map_location='cpu');model=make_model(ck['condition_dim'],ck['cfg']);model.load_state_dict(ck['state']);cond,_,rv=inputs(mode,split,teacher);vec=predict(model,mode,cond,rv,seed+(1000 if split=='val' else 2000))
                assert np.isfinite(vec).all();np.save(score_dir/f'{key}_vectors.npy',vec)
                stat=evaluate_vectors(u,vec,truth,users,save=score_dir/f'{key}.npz')
            resources.append({'stage':'cold_generation_scoring','tag':tag,'transfer':mode,'split':split,**met.result});records.append({'kind':kind,'seed':seed,'transfer':mode,'split':split,'tag':tag,**stat})
            if split=='val' and mode in methods:
                prior=json.loads((ROOT/f'results/transfers/{tag}__{mode}/finished.json').read_text());assert abs(stat['ndcg20']-prior['validation']['ndcg20'])<1e-12
            print(json.dumps(records[-1]),flush=True)
    pd.DataFrame(records).to_csv(ROOT/'results/all_metrics_partial.csv',index=False)

# Same graph histories for independent content-only controls (no extra held-out warm edges).
for method in ['TFIDF_cosine','SVD128_cosine','random']:
    with Meter() as met:
        if method=='TFIDF_cosine':feat=sp.load_npz(ROOT/'data/warm_tfidf.npz').tocsr();profile=normalize(x@feat)
        elif method=='SVD128_cosine':profile=normalize(x@cw)
        for split in ['val','test']:
            truth=sp.load_npz(ROOT/f'data/{split}_interactions.npz').tocsr();users=np.load(ROOT/f'data/{split}_users.npy');top=[]
            if method=='TFIDF_cosine':f=sp.load_npz(ROOT/f'data/{split}_tfidf.npz').tocsr()
            elif method=='SVD128_cosine':f=np.load(ROOT/f'data/{split}_content.npy')
            rg=np.random.default_rng(93001 if split=='val' else 93002)
            for st in range(0,len(users),128):
                us=users[st:st+128]
                if method=='random':s=rg.random((len(us),truth.shape[1]),dtype=np.float32)
                else:
                    s=profile[us]@f.T
                    if sp.issparse(s):s=s.toarray()
                top.append(rank_scores(s))
            top=np.concatenate(top);y=truth[users].tocsr();arr=metrics_from_top(top,y)
            np.savez_compressed(score_dir/f'{method}__{split}.npz',users=users,top=top,**arr)
            stat={'n_users':len(users),'n_items':truth.shape[1],'n_targets':y.nnz,'recall20':float(arr['recall'].mean()),'ndcg20':float(arr['ndcg'].mean()),'precision20':float(arr['precision'].mean()),'catalog_coverage':len(np.unique(top))/truth.shape[1]}
            h=y[np.arange(len(users))[:,None],top];h=h.toarray() if sp.issparse(h) else np.asarray(h);hit=np.bincount(top.ravel(),weights=h.ravel(),minlength=y.shape[1]);den=np.asarray(y.sum(0)).ravel();mask=den>0;stat['item_macro_recall']=float((hit[mask]/den[mask]).mean())
            records.append({'kind':'content_baseline','seed':0,'transfer':method,'split':split,'tag':method,**stat});print(json.dumps(records[-1]),flush=True)
    resources.append({'stage':'content_scoring','tag':method,**met.result})
pd.DataFrame(records).to_csv(ROOT/'results/all_metrics.csv',index=False);pd.DataFrame(resources).to_csv(ROOT/'results/evaluation_resources.csv',index=False)
assert all(sha(ROOT/f)==h for f,h in hashes.items())
dump(ROOT/'results/evaluation_finished.json',{'rows':len(records),'cold_test_users':9063,'test_candidates':873,'all_checkpoint_hashes_unchanged':True,'validation_replays_all_equal':True,'completed_time':time.time()})
