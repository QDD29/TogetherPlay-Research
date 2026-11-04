import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from common import *
import shutil,sys,platform
import torch
p=OLD/'data';d=ROOT/'data'
for name in ['warm_interactions.npz','val_interactions.npz','test_interactions.npz','val_users.npy','test_users.npy','warm_content.npy','val_content.npy','test_content.npy','warm_reference.npy','val_reference.npy','test_reference.npy','warm_item_ids.npy','val_item_ids.npy','test_item_ids.npy','warm_tfidf.npz','val_tfidf.npz','test_tfidf.npz']:
    shutil.copy2(p/name,d/name)
x=sp.load_npz(d/'warm_interactions.npz').tocsr();rng=np.random.default_rng(930271)
tr=[];vr=[];vc=[];ter=[];tec=[]
for u in range(x.shape[0]):
    ids=x.indices[x.indptr[u]:x.indptr[u+1]];n=len(ids)
    if n>=10:
        order=rng.permutation(n);v=max(1,int(n*.05));t=max(1,int(n*.05));vid=ids[order[:v]];tid=ids[order[v:v+t]];left=ids[order[v+t:]]
        vr.extend([u]*v);vc.extend(vid);ter.extend([u]*t);tec.extend(tid)
    else:left=ids
    tr.extend(zip([u]*len(left),left))
rr,cc=np.array(tr,dtype=np.int32).T
train=sp.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=x.shape)
wv=sp.csr_matrix((np.ones(len(vr),np.float32),(vr,vc)),shape=x.shape)
wt=sp.csr_matrix((np.ones(len(ter),np.float32),(ter,tec)),shape=x.shape)
for name,mat in [('graph_train',train),('warm_validation',wv),('warm_test',wt)]:sp.save_npz(d/f'{name}.npz',mat)
assert (train+wv+wt-x).nnz==0
assert train.multiply(wv).nnz==train.multiply(wt).nnz==wv.multiply(wt).nnz==0
for split in ['val','test']:
    users=np.load(d/f'{split}_users.npy');assert (np.diff(train.indptr)[users]>=5).all()
wi=np.load(d/'warm_item_ids.npy');vi=np.load(d/'val_item_ids.npy');ti=np.load(d/'test_item_ids.npy')
assert len(set(wi)&set(vi))==len(set(wi)&set(ti))==len(set(vi)&set(ti))==0
ref=np.load(d/'warm_reference.npy');assert (ref!=np.arange(len(wi))).all()
audit={'source_zip_sha256':sha('/mnt/data/Steam_ColdItem_Feasibility_2026-10-27.zip'),'users':x.shape[0],'warm_items':x.shape[1],'all_warm_edges':x.nnz,'graph_train_edges':train.nnz,'warm_validation_edges':wv.nnz,'warm_test_edges':wt.nnz,'warm_validation_users':int((np.diff(wv.indptr)>0).sum()),'warm_test_users':int((np.diff(wt.indptr)>0).sum()),'cold_val_items':len(vi),'cold_test_items':len(ti),'cold_val_users':len(np.load(d/'val_users.npy')),'cold_test_users':len(np.load(d/'test_users.npy')),'cold_isolation_and_reference_checks':True,'file_hashes':{f.name:sha(f) for f in d.iterdir()}}
dump(ROOT/'results/input_audit.json',audit)
protocol={'purpose':'Full-data controlled backbone comparison; historical studied split, exploratory not new independent confirmation.', 'created_before_training':True,'backbones':['mf','lightgcn','xsimgcl','dimcl'],'dimcl_meaning':'Released LightGCN+DimCL, not XSimGCL+DimCL; 2 propagation layers, no ego in DimCL/XSimGCL average per released code.', 'graph':'Only graph_train edges among warm items; per-user 5% warm validation + 5% warm test when n>=10. No cold edges, no ownership inputs. Cold evaluation cohort unchanged.', 'seeds':[17,29,43], 'hparam_pilot_seed':17, 'pilot_configs':{'mf':[{'lr':.003,'cl_weight':0},{'lr':.01,'cl_weight':0}],'lightgcn':[{'lr':.003,'cl_weight':0},{'lr':.01,'cl_weight':0}],'xsimgcl':[{'lr':.003,'cl_weight':.05},{'lr':.003,'cl_weight':.2}],'dimcl':[{'lr':.003,'cl_weight':.05},{'lr':.003,'cl_weight':.2}]},'teacher':{'dim':64,'epochs':30,'batch_size':65536,'negative_samples_per_positive':1,'all_training_edges_per_epoch':True,'regularizer':.0001,'layers':2,'eps':.2,'temp':.2,'dimcl_gumbel_taus':[.001,.001,.001],'cl_max_distinct_nodes_per_side':512,'evaluation_epochs':[5,10,15,20,25,30],'teacher_selection':'Best warm-validation NDCG@20 checkpoint/config on seed17; lock config for seeds29,43; each seed checkpoint selected on warm validation only.'},'generation':{'methods':['dm_content','dm_retrieval_direct','dm_reference_residual'],'epochs':100,'batch_size':256,'steps':200,'dim':64,'keep_original_generator_hyperparameters':True,'selection':'Checkpoint only on cold validation NDCG@20 at epochs20,40,60,80,100. Generators retrained separately for every backbone/seed. All hyperparams and checkpoints frozen before cold/warm test.','paired_generation_seed':'same as corresponding backbone seed; 3 end-to-end coupled seeds, not shared teacher','scaling':'item/=maxabs(warm_item), user*=maxabs(warm_item); preserve dot products; residual=(target-reference)/2 same as previous'},'baselines':['TFIDF_cosine','SVD128_cosine','nearest_warm_copy','ridge_content_mapping'],'primary_decision':'cold-test NDCG@20 and Recall@20 for fixed residual pipeline; report warm task separately. Candidate rank by validation selected before test.','uncertainty':'Report seed SD and paired differences separately; user clustering bootstrap of seed-mean scores does not capture item-split sampling; no claim of universal best.','resources':'2 intraop CPU threads per worker, max2 concurrent workers; each worker process peak RSS10ms+HWM, CPU-only; record wall time and machine CPU, cgroup RAM.','deviations':'Common large BPR batches, 512-node CL subsamples, common raw-embedding squared-L2, 30 epoch budget, portable CPU CSR. DimCL factor1 exact algebraic reduction, autograd.grad instead of temporary backwards cleared upstream; preserve released factor pairing. Not full paper reproduction.'}
dump(ROOT/'protocol.json',protocol)
dump(ROOT/'provenance/environment.json',{'python':sys.version,'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'platform':platform.platform(),'cpu_count':os.cpu_count(),'cgroup_cpu':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),'cgroup_memory':Path('/sys/fs/cgroup/memory.max').read_text().strip()})
print(json.dumps(audit,indent=2))
