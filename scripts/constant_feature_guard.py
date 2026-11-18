"""One fixed post-test projection of unidentifiable constant feature directions.

This supplement never edits V1 source, checkpoints, candidates, or results.
Mask fitting reads effective training feedback features only, including their
raw player-swapped representations. No optimizer, refit, search, or seed choice.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

from togetherplay.models import FeatureLayout, build_model
from togetherplay.factorized import CandidateBatch, FactorizedPredictor

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'audit/constant_guard_protocol.json'
APPLICATION = ROOT/'audit/constant_guard_application.json'
GUARD_ROOT = ROOT/'checkpoints/constant_guard'
CANDIDATE_KEYS = ('u','v','g','a','context')
TOLERANCE = 1e-6

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def read_json(path):return json.loads(Path(path).read_text())
def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def frozen_v1_paths():
    paths=[]
    for top in ['src','configs','data','checkpoints','results']:
        for p in (ROOT/top).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts or 'constant_guard' in p.parts:continue
            paths.append(p)
    paths += [ROOT/'audit/all_models_frozen_before_test.json']
    paths += sorted((ROOT/'audit').glob('selection_*.json'))
    return sorted(set(paths))

def verify_frozen(protocol):
    expected=protocol['frozen_v1_sha256']
    changed=[p for p,h in expected.items() if not (ROOT/p).is_file() or sha256(ROOT/p)!=h]
    if changed:raise AssertionError(f'V1 frozen artifacts changed: {changed[:8]}')
    return dict(checked_files=len(expected),all_unchanged=True)

def feature_matrix(c,users,games):
    return np.column_stack([users[c['u']],users[c['v']],games[c['g']],np.eye(6,dtype=np.float32)[c['a']],c['context']]).astype(np.float32)

def strict_constant_mask(x,layout,mean,scale):
    """Require exact constants AND normalized zeros in both raw directions.

    An original-role-only constant is deliberately insufficient. Near-constant
    features, and constants differing from the checkpoint mean, are not masked.
    """
    x=np.asarray(x,dtype=np.float32);mean=np.asarray(mean,dtype=np.float32);scale=np.asarray(scale,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=layout.input_dim or len(x)==0:raise ValueError('Invalid training matrix')
    if not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError('Nonfinite input or invalid normalization')
    swapped=layout.swap(x)
    lo=np.minimum(x.min(0),swapped.min(0));hi=np.maximum(x.max(0),swapped.max(0))
    zero=((lo-mean)/scale==0)&((hi-mean)/scale==0)
    mask=(lo==hi)&zero
    permutation,_=layout.permutation()
    if not np.array_equal(mask,mask[permutation]):
        raise ValueError('Eligible zero-normalized constant columns are not closed under role swap')
    return np.flatnonzero(mask).astype(np.int64)

def first_layer_weights(model):
    if model.kind=='independent_ensemble':
        return [(f'core.members.{i}.layers.0.weight',m.layers[0].weight) for i,m in enumerate(model.core.members)]
    return [('core.layers.0.weight',model.core.layers[0].weight)]

def project_copy(model,mask):
    """Clone, then modify only the specified first weight columns."""
    out=copy.deepcopy(model).eval();mask=np.asarray(mask,dtype=np.int64)
    if len(mask)!=len(np.unique(mask)) or (len(mask) and ((mask<0).any() or (mask>=model.layout.input_dim).any())):raise ValueError('Invalid mask')
    names=[]
    with torch.no_grad():
        for name,weight in first_layer_weights(out):
            weight[:,torch.as_tensor(mask,device=weight.device)]=0
            names.append(name)
    expected=copy.deepcopy(model.state_dict())
    for name in names:expected[name][:,mask]=0
    if any(not torch.equal(out.state_dict()[k],v) for k,v in expected.items()):raise AssertionError('Unexpected parameter/buffer change')
    return out,names

def predict(model,x,*,members=False,batch_size=2048):
    if not isinstance(model,torch.nn.Module):return model.predict(x).astype(np.float32)
    ys=[];model.eval()
    with torch.inference_mode():
        for st in range(0,len(x),batch_size):
            xb=torch.from_numpy(np.ascontiguousarray(x[st:st+batch_size],dtype=np.float32))
            ys.append((model.forward_members(xb) if members else model(xb)).numpy())
    return np.concatenate(ys)

def load_model(path):
    path=Path(path)
    if path.suffix=='.joblib':return joblib.load(path)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    m=build_model(**ck['config']);m.load_state_dict(ck['state_dict']);m.eval();return m

def explicit_normalization_mask_members(model,x,mask,batch_size=2048):
    """Independent local calculation of the equivalent normalization mask."""
    ys=[]
    with torch.inference_mode():
        for st in range(0,len(x),batch_size):
            xb=torch.from_numpy(np.ascontiguousarray(x[st:st+batch_size],dtype=np.float32))
            z=model.normalize(xb);z[:,mask]=0
            y=model.core.forward_members(z)
            if model.symmetric:
                zs=model.normalize(model.swap(xb));zs[:,mask]=0
                y=.5*(y+model.core.forward_members(zs))
            ys.append(y.numpy())
    return np.concatenate(ys)

def prepare_protocol():
    if PROTOCOL.exists() or APPLICATION.exists() or GUARD_ROOT.exists():raise RuntimeError('Protocol/application/guard directory already exists; refusing to overwrite a study.')
    config=read_json(ROOT/'configs/cpu_rebuild.json');models={}
    for family in config['families']:
        s=read_json(ROOT/f'audit/selection_{family}.json')
        models[family]=dict(selected_tabm=s['selected_tabm'],selection_sha256=sha256(ROOT/f'audit/selection_{family}.json'),models={name:dict(source_checkpoint=r['checkpoint'],source_sha256=sha256(ROOT/r['checkpoint']),original_policy=r['validation_policy'],training_spec=r['training_spec']) for name,r in s['models'].items()})
    assert sum(len(f['models']) for f in models.values())==38
    assert all(f['selected_tabm']=='tabm8' for f in models.values())
    p=dict(study_id='2026-11-04-constant-guard-post-test-v1',created_utc=datetime.now(timezone.utc).isoformat(),status='PREDECLARED_BEFORE_GUARD_CHECKPOINTS_AND_NEW_HOLDOUT',
        study_scope='One post-test engineering repair supplement. V1 test outcomes motivated this intervention; this study is not test-blind and does not replace or revise V1 main-test results.',
        intervention='One deterministic train-only first-layer weight projection; no retraining, optimizer steps, hyperparameter selection, model selection, policy selection, or seed search.',
        mask_rule='Union of effective-feedback training x and raw player-swapped S(x): exact raw min==max AND both normalize to exact zero under the original saved normalization. Mask every such column, no near-constant threshold.',
        projected_parameters='Only first-layer W[:,mask]=0. TabM shared W; all independent ensemble members. Keep r/s/bias, all later parameters, mean/scale, original configuration and selected epoch unchanged. Copy HGB bytes unchanged.',
        equality_tolerance=TOLERANCE,training_validation_checks='Every effective training row and every saved prediction-validation row, all member outputs as well as averaged outputs; role-swapped representations included in mask fitting.',
        factorized_check='Fresh cache after projection, saved prediction-validation candidates plus already exposed V1 B/market000 candidate features including non-multiplayer personal and no-op rows. No labels used in mask fitting.',
        primary_analysis='coordination/B guarded tabm8 versus frozen V1 symmetric-MLP identity with same guard; original_tabm8 is an additional paired same-pool reference, not reselected.',
        config=config,base_config_sha256=sha256(ROOT/'configs/cpu_rebuild.json'),family_order=config['families'],models=models,
        evaluation_identifiers=38,
        holdout=dict(markets_per_family_regime=80,regimes=['A','B'],candidate_seed_A='150000 + market_index',candidate_seed_B='160000 + market_index',execute_seed='180000 + family_index*2000 + (1000 if B else 0) + market_index',world_seed=config['seed'],expected_markets=1280,scope='Only fresh event/candidate random streams. Same synthetic world, original fitted backbone, known users and pair partitions. A uses previously observed feedback train pairs. B uses the original held-out pair partition. Not new users, not an independent world.',retry_policy='No seed replacement or outcome-based rerun. Runtime failures must be recorded separately and resumed only at the identical frozen seed/input.'),
        methods='All 38 guarded evaluation identities in their original families, plus personal_only, fixed_partner, invite_only, double_only, milp, no_recommendation, oracle; additionally original_tabm8 in every pool under its original policy.',
        bootstrap=dict(resamples=2000,seed=17,unit='paired market',scope='Conditional paired-market bootstrap; fixed world/model seeds and overlapping user rosters. Not multi-seed, independent-user, or real-world evidence.'),
        source_diagnostic='audit/distribution_shift_diagnostic.json',source_diagnostic_sha256=sha256(ROOT/'audit/distribution_shift_diagnostic.json'),
        frozen_v1_sha256={str(p.relative_to(ROOT)):sha256(p) for p in frozen_v1_paths()})
    write_json(PROTOCOL,p)
    print(json.dumps(dict(protocol=str(PROTOCOL),sha256=sha256(PROTOCOL),evaluation_identifiers=38,frozen_files=len(p['frozen_v1_sha256'])),ensure_ascii=False),flush=True)

def apply_guard():
    if not PROTOCOL.exists():raise RuntimeError('Prepare the protocol first')
    if APPLICATION.exists() or GUARD_ROOT.exists():raise RuntimeError('Guard application already exists; refusing a second intervention.')
    p=read_json(PROTOCOL);integrity_before=verify_frozen(p);protocol_hash=sha256(PROTOCOL)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);started=time.perf_counter()
    tables=np.load(ROOT/'data/observable_features.npz');users,games=tables['users'],tables['games']
    layout=FeatureLayout(users.shape[1],games.shape[1],6,9,action_swap=[0,1,3,2,4,5],context_swap=[1,0,3,2,4,5,6,7,8])
    records=[]
    for family in p['family_order']:
        t=np.load(ROOT/f'data/simulation/{family}/training.npz');v=np.load(ROOT/f'data/simulation/{family}/validation.npz')
        usable=t['feedback_complete']
        assert np.isfinite(t['label'][usable]).all() and np.isfinite(t['weight'][usable]).all() and (t['weight'][usable]>0).all()
        x=feature_matrix(t,users,games)[usable];xv=feature_matrix(v,users,games)
        prior=np.load(ROOT/f'results/predictions/{family}_B_market000.npz')
        qa={k:np.concatenate([v[k],prior[k]]) for k in CANDIDATE_KEYS};xqa=feature_matrix(qa,users,games)
        destination=GUARD_ROOT/family;destination.mkdir(parents=True,exist_ok=True)
        for name,rec in p['models'][family]['models'].items():
            source=ROOT/rec['source_checkpoint'];original=load_model(source)
            out=destination/(name+source.suffix)
            entry=dict(family=family,model=name,source_checkpoint=rec['source_checkpoint'],source_sha256=sha256(source),guard_checkpoint=str(out.relative_to(ROOT)),original_policy=rec['original_policy'],train_rows=len(x),prediction_validation_rows=len(xv),protocol_sha256=protocol_hash)
            if source.suffix=='.joblib':
                mean=x.mean(0);scale=np.maximum(x.std(0),.01);mask=strict_constant_mask(x,layout,mean,scale)
                shutil.copy2(source,out);guarded=load_model(out)
                used_features=set()
                for iteration in original._predictors:
                    for tree in iteration:
                        nodes=tree.nodes
                        used_features.update(int(i) for i in nodes['feature_idx'][~nodes['is_leaf'].astype(bool)])
                assert not (used_features & set(mask.tolist()))
                entry.update(mask=mask.tolist(),mask_closed_under_role_swap=True,modified_parameters=[],byte_identical=sha256(source)==sha256(out),hgb_mask_features_used_in_nonleaf_splits=[],training_max_abs_difference=float(np.max(np.abs(predict(original,x)-predict(guarded,x)))),prediction_validation_max_abs_difference=float(np.max(np.abs(predict(original,xv)-predict(guarded,xv)))))
                qp=xqa.copy();qp[:,mask]=mean[mask]
                entry['hgb_constant_input_invariance_max_abs_difference']=float(np.max(np.abs(predict(original,xqa)-predict(original,qp))))
                assert entry['byte_identical'] and entry['hgb_constant_input_invariance_max_abs_difference']==0
                entry['factorized_equivalence']='not_applicable_to_HGB'
            else:
                mean=original.input_mean.numpy();scale=original.input_scale.numpy();mask=strict_constant_mask(x,original.layout,mean,scale)
                if not len(mask):raise AssertionError('No eligible constants; unexpected for this predeclared dataset')
                guarded,names=project_copy(original,mask)
                diffs={}
                for label,data in [('training',x),('prediction_validation',xv)]:
                    a=predict(original,data,members=True);b=predict(guarded,data,members=True)
                    diffs[label+'_max_member_abs_difference']=float(np.max(np.abs(a-b)))
                    diffs[label+'_max_abs_difference']=float(np.max(np.abs(a.mean(1)-b.mean(1))))
                explicit=explicit_normalization_mask_members(original,xqa,mask);gp=predict(guarded,xqa,members=True)
                diffs['weight_projection_vs_normalization_mask_max_member_abs_difference']=float(np.max(np.abs(explicit-gp)))
                predictor=FactorizedPredictor(guarded,users,games)
                factorized=predictor.predict_members(CandidateBatch(**qa),batch_size=2048).numpy()
                diffs['factorized_max_member_abs_difference']=float(np.max(np.abs(factorized-gp)))
                diffs['factorized_max_abs_difference']=float(np.max(np.abs(factorized.mean(1)-gp.mean(1))))
                if any(d>TOLERANCE for d in diffs.values()):raise AssertionError((family,name,diffs))
                checkpoint=torch.load(source,map_location='cpu',weights_only=True)
                checkpoint['state_dict']={k:v.detach().cpu().clone() for k,v in guarded.state_dict().items()}
                checkpoint['constant_guard']=dict(mask=mask.tolist(),source_checkpoint=rec['source_checkpoint'],source_sha256=rec['source_sha256'],modified_parameters=names,protocol_sha256=protocol_hash,intervention=p['intervention'])
                torch.save(checkpoint,out)
                entry.update(mask=mask.tolist(),mask_closed_under_role_swap=True,modified_parameters=names,all_other_parameters_and_buffers_identical=True,**diffs)
                entry['factorized_qa_rows']=len(xqa);entry['factorized_qa_nonmultiplayer_personal_rows']=int(((qa['a']==1)&(games[qa['g'],32]==0)).sum())
                entry['factorized_qa_noop_rows']=int((qa['a']==0).sum())
                del predictor,explicit,gp,factorized
            entry['guard_sha256']=sha256(out);entry['status']='PASS'
            assert entry['training_max_abs_difference']<=TOLERANCE and entry['prediction_validation_max_abs_difference']<=TOLERANCE
            records.append(entry)
            del original,guarded;gc.collect()
        print('GUARDED',family,len(p['models'][family]['models']),flush=True)
    assert len(records)==38
    after=verify_frozen(p);assert sha256(PROTOCOL)==protocol_hash
    result=dict(status='PASS',study_id=p['study_id'],protocol_sha256=protocol_hash,implementation_sha256=sha256(Path(__file__)),created_utc=datetime.now(timezone.utc).isoformat(),evaluation_identifiers=len(records),neural_identities=sum(bool(r['modified_parameters']) for r in records),hgb_identities=sum(not bool(r['modified_parameters']) for r in records),records=records,integrity_before=integrity_before,integrity_after=after,no_training_or_selection_performed=True,guarded_holdout_generated=False,elapsed_seconds=time.perf_counter()-started)
    write_json(APPLICATION,result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True)

def replay_guard():
    """Reconstruct the projection in memory and verify saved guarded artifacts."""
    p=read_json(PROTOCOL);application=read_json(APPLICATION);verify_frozen(p)
    assert application['protocol_sha256']==sha256(PROTOCOL)
    checks=[]
    for r in application['records']:
        source=ROOT/r['source_checkpoint'];destination=ROOT/r['guard_checkpoint']
        assert sha256(source)==r['source_sha256'] and sha256(destination)==r['guard_sha256']
        if destination.suffix=='.joblib':
            assert sha256(source)==sha256(destination)
            checks.append(dict(family=r['family'],model=r['model'],byte_identical=True))
        else:
            original=load_model(source);reconstructed,_=project_copy(original,np.array(r['mask']))
            saved=load_model(destination)
            same=all(torch.equal(v,saved.state_dict()[k]) for k,v in reconstructed.state_dict().items())
            assert same
            checks.append(dict(family=r['family'],model=r['model'],all_reconstructed_state_tensors_identical=True))
    result=dict(status='PASS',operation='read-only deterministic projection replay',checks=checks,evaluation_identifiers=len(checks),integrity=verify_frozen(p))
    write_json(ROOT/'audit/constant_guard_replay.json',result)
    print(json.dumps(dict(status='PASS',evaluation_identifiers=len(checks),output='audit/constant_guard_replay.json')),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare-protocol','apply','replay']);args=parser.parse_args()
    if args.operation=='prepare-protocol':prepare_protocol()
    elif args.operation=='apply':apply_guard()
    else:replay_guard()

# 处理训练中不变的特征
