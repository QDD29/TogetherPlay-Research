"""Read-only from-init-refit -> fixed guard linkage; no new training."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from togetherplay.models import build_model
from constant_feature_guard import project_copy,predict,feature_matrix

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

parser=argparse.ArgumentParser()
parser.add_argument('--project-root',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();root=args.project_root
paths={'from_initialization_refit':root/'audit/refit/refit.pt','final_guard':root/'checkpoints/constant_guard/coordination/tabm8.pt','observable_features':root/'data/observable_features.npz','prediction_validation':root/'data/simulation/coordination/validation.npz'}
before={k:sha(p) for k,p in paths.items()}
torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.perf_counter()
refit=torch.load(paths['from_initialization_refit'],map_location='cpu',weights_only=True)
final=torch.load(paths['final_guard'],map_location='cpu',weights_only=True)
rm=build_model(**refit['config']);rm.load_state_dict(refit['state_dict']);rm.eval()
reconstructed,modified=project_copy(rm,np.array([132,154],dtype=np.int64))
fm=build_model(**final['config']);fm.load_state_dict(final['state_dict']);fm.eval()
a=reconstructed.state_dict();b=fm.state_dict();checks=[]
assert a.keys()==b.keys()
for k in a:
    assert a[k].shape==b[k].shape and a[k].dtype==b[k].dtype
    difference=(a[k].to(torch.float64)-b[k].to(torch.float64)).abs()
    checks.append({'tensor':k,'shape':list(a[k].shape),'dtype':str(a[k].dtype),'exact_equal':torch.equal(a[k],b[k]),'max_abs_difference':float(difference.max()) if difference.numel() else 0.})
f=np.load(paths['observable_features']);v=np.load(paths['prediction_validation'])
x=feature_matrix(v,f['users'],f['games'])
pr=predict(reconstructed,x,members=True);pf=predict(fm,x,members=True)
max_member=float(np.max(np.abs(pr-pf)));max_mean=float(np.max(np.abs(pr.mean(1)-pf.mean(1))))
after={k:sha(p) for k,p in paths.items()};all_exact=all(c['exact_equal'] for c in checks)
result={'status':'PASS' if all_exact and max_member<=1e-6 and before==after else 'FAIL','scope':'Read-only linkage check: previously executed from-initialization frozen-configuration refit followed by the already fixed deterministic guard projection. No new training, selection, or checkpoint writes.','mask':[132,154],'modified_parameters':modified,'source_files':{k:str(p) for k,p in paths.items()},'input_sha256_before':before,'all_input_files_unchanged':before==after,'configuration_equal':refit['config']==final['config'],'state_tensor_count':len(checks),'all_state_tensors_exactly_equal':all_exact,'state_tensor_checks':checks,'prediction_validation_rows':len(x),'validation_member_max_abs_difference':max_member,'validation_mean_max_abs_difference':max_mean,'validation_member_outputs_exactly_equal':bool(np.array_equal(pr,pf)),'validation_mean_outputs_exactly_equal':bool(np.array_equal(pr.mean(1),pf.mean(1))),'torch_version':torch.__version__,'threads':1,'elapsed_seconds':time.perf_counter()-start}
args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['state_tensor_checks','input_sha256_before','source_files']},ensure_ascii=False))

# 用重训结果核验常数特征修复
