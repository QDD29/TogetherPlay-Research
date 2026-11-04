from __future__ import annotations
import copy,json,time,traceback
from pathlib import Path
import numpy as np,pandas as pd,torch,joblib,optuna
from sklearn.ensemble import HistGradientBoostingRegressor
from .common import ROOT,dump_json,read_json,seed_everything,sha256
from .data import Dataset
from .models import FeatureLayout,build_model,count_parameters,matching_ensemble_width,branch_mse_loss
from .simulator import World,training_candidates,market_candidates,subset,EXPOSURES
from .allocation import greedy,exact,validate_allocation

MODEL_NAMES=['plain_mlp','symmetric_mlp','tabm1','tabm4','tabm8','tabm16','independent_ensemble','hgb']

def layout_of(world):
    return FeatureLayout(world.users.shape[1],world.games.shape[1],6,9,action_swap=[0,1,3,2,4,5],context_swap=[1,0,3,2,4,5,6,7,8])

def predict(model,x,batch_size=4096):
    if isinstance(model,torch.nn.Module):
        model.eval();ys=[]
        with torch.inference_mode():
            for i in range(0,len(x),batch_size):ys.append(model(torch.from_numpy(np.ascontiguousarray(x[i:i+batch_size],dtype=np.float32))).numpy())
        return np.concatenate(ys)
    return model.predict(x).astype(np.float32)

def load_model(path):
    path=Path(path)
    if path.suffix=='.joblib':return joblib.load(path)
    ck=torch.load(path,map_location='cpu',weights_only=False);m=build_model(**ck['config']);m.load_state_dict(ck['state_dict']);m.eval();return m

def fit_one(name,spec,layout,x,y,weight,xv,yv,seed,threads,checkpoint):
    seed_everything(seed,threads);start=time.perf_counter();history=[]
    if name=='hgb':
        model=HistGradientBoostingRegressor(max_iter=spec['epochs']*10,learning_rate=spec['hgb_lr'],max_leaf_nodes=spec['leaves'],l2_regularization=1.,min_samples_leaf=30,early_stopping=False,random_state=seed)
        model.fit(x,y,sample_weight=weight);elapsed=time.perf_counter()-start;joblib.dump(model,checkpoint)
        return model,dict(training_seconds=elapsed,parameters=None,selected_epoch=spec['epochs']*10,history=[])
    kind='tabm' if name.startswith('tabm') else name;branches=int(name[4:]) if name.startswith('tabm') else (4 if name=='independent_ensemble' else 1)
    width=spec['width']
    if kind=='independent_ensemble':
        target=count_parameters(build_model('tabm',layout,width=width,depth=spec['depth'],branches=8))
        width=matching_ensemble_width(layout.input_dim,target,spec['depth'],branches=4)
    mean=x.mean(0);scale=np.maximum(x.std(0),.01)
    model=build_model(kind,layout,width=width,depth=spec['depth'],branches=branches,dropout=spec['dropout'],mean=mean,scale=scale)
    opt=torch.optim.AdamW(model.parameters(),lr=spec['lr'],weight_decay=1e-4)
    xt=torch.from_numpy(x);yt=torch.from_numpy(y);wt=torch.from_numpy(weight);rng=np.random.default_rng(seed+500)
    best=np.inf;best_state=None;best_ep=0;train_seconds=0.
    for ep in range(1,spec['epochs']+1):
        model.train();order=rng.permutation(len(x));losses=[];t=time.perf_counter()
        for st in range(0,len(order),spec['batch_size']):
            idx=order[st:st+spec['batch_size']];opt.zero_grad(set_to_none=True)
            loss=model.loss(xt[idx],yt[idx],wt[idx]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(loss.detach()))
        train_seconds+=time.perf_counter()-t
        pred=predict(model,xv);rmse=float(np.sqrt(np.mean((pred-yv)**2)))
        history.append(dict(epoch=ep,train_mse=float(np.mean(losses)),validation_expected_rmse=rmse))
        if rmse<best:best=rmse;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};best_ep=ep
    model.load_state_dict(best_state);model.eval()
    torch.save(dict(config=model.export_config(),state_dict=model.state_dict(),training_spec=spec,seed=seed,selected_epoch=best_ep,training_seconds=train_seconds),checkpoint)
    return model,dict(training_seconds=train_seconds,fit_and_epoch_validation_seconds=time.perf_counter()-start,parameters=count_parameters(model),selected_epoch=best_ep,history=history)

def validation_policy(model,w,markets):
    records=[]
    for c,roster,t in markets:records.append((c,roster,t,predict(model,w.feature_matrix(c))))
    scores=[]
    for alpha in [0.,1.]:
        for penalty in [0.,.03]:
            num=0.;den=0
            for c,roster,t,p in records:
                ids=greedy(c,p,int(w.config['market']['budget_fraction']*len(roster)),alpha,penalty);num+=float(t['expected'][ids].sum());den+=len(roster)
            scores.append(dict(alpha=alpha,penalty=penalty,value=num/den))
    return max(scores,key=lambda x:(x['value'],-x['penalty'],-x['alpha'])),scores

def specs_from(config):
    j=config['joint']
    return [dict(width=w,lr=lr,depth=j['depth'],dropout=j['dropout'],epochs=j['epochs'],batch_size=j['batch_size'],leaves=leaves,hgb_lr=hlr)
            for w,lr,leaves,hlr in zip(j['widths'],j['learning_rates'],[15,31],[.05,.10])]

def run_training(config):
    seed_everything(config['seed'],config['threads']);d=Dataset();w=World(d,config);w.save_features();layout=layout_of(w)
    dump_json(ROOT/'audit'/'joint_protocol_before_training.json',dict(config=config,config_sha256=sha256(ROOT/'configs'/'cpu_rebuild.json'),simulator_sha256=sha256(Path(__file__).with_name('simulator.py')),test_generated=False,
        design='coordination full ablation; seven other mechanisms use primary-validation-selected frozen configurations',outcome='IPW-complete-feedback realized utility; expected utilities only for validation/evaluation'))
    order=['coordination']+[f for f in config['families'] if f!='coordination'];primary=None;all_trials=[]
    for family in order:
        ckdir=ROOT/'checkpoints'/family;ckdir.mkdir(parents=True,exist_ok=True)
        out=ROOT/'data'/'simulation'/family;out.mkdir(parents=True,exist_ok=True)
        fi=config['families'].index(family);cand=training_candidates(d,w,config['joint']['training_contexts'],'train',10000)
        obs=w.execute(cand,family,20000+fi);np.savez_compressed(out/'training.npz',**cand,**obs)
        valid=obs['feedback_complete'];x=w.feature_matrix(subset(cand,valid));y=obs['label'][valid];weights=obs['weight'][valid]
        seen=np.unique(cand['pair'][valid&(cand['pair']>=0)]);np.save(out/'observed_train_pairs.npy',seen)
        cv=training_candidates(d,w,config['joint']['prediction_validation_contexts'],'validation',30000)
        tv=w.truth(cv,family);xv=w.feature_matrix(cv);yv=tv['expected'];np.savez_compressed(out/'validation.npz',**cv,expected=yv)
        markets=[]
        for i in range(config['market']['validation_markets']):
            c,r=market_candidates(d,w,'validation',40000+i,config['market']);markets.append((c,r,w.truth(c,family)))
        if family=='coordination':names=MODEL_NAMES
        else:names=['symmetric_mlp',primary['selected_tabm'],'independent_ensemble','hgb']
        selected={};run_summary=[]
        for name in names:
            candidates=specs_from(config) if family=='coordination' else [primary['models'][name]['training_spec']]
            study=optuna.create_study(direction='maximize',sampler=optuna.samplers.RandomSampler(seed=config['seed']))
            best_value=-np.inf;chosen=None
            for trial_id,spec in enumerate(candidates):
                trial=study.ask();trial.set_user_attr('predefined_configuration',spec)
                path=ckdir/(f'{name}_trial{trial_id}'+('.joblib' if name=='hgb' else '.pt'))
                record=dict(family=family,model=name,trial=trial_id,training_rows=len(x),checkpoint=str(path.relative_to(ROOT)),training_spec=spec)
                try:
                    model,info=fit_one(name,spec,layout,x,y,weights,xv,yv,config['seed'],config['threads'],path)
                    policy,policies=validation_policy(model,w,markets);pv=predict(model,xv)
                    record.update(status='COMPLETE',**info,validation_policy=policy,all_policies=policies,validation_rmse=float(np.sqrt(np.mean((pv-yv)**2))),validation_mae=float(np.mean(abs(pv-yv))),sha256=sha256(path))
                    study.tell(trial,policy['value'])
                    if policy['value']>best_value:best_value=policy['value'];chosen=record.copy()
                    print('JOINT',family,name,trial_id,'seconds',round(info['training_seconds'],2),'val',round(policy['value'],6),'rmse',round(record['validation_rmse'],5),flush=True)
                except Exception as e:
                    record.update(status='FAIL',error=str(e),traceback=traceback.format_exc());study.tell(trial,state=optuna.trial.TrialState.FAIL);print(record['traceback'],flush=True)
                all_trials.append(record);run_summary.append(record)
                dump_json(ROOT/'results'/'all_training_trials.json',all_trials)
            if chosen is None:raise RuntimeError(f'All trials failed for {family}/{name}')
            selected[name]=chosen
        # Keep width/lr fixed for an interpretable branch ablation in addition
        # to the separately validation-selected primary comparators.
        if family=='coordination':
            for original,alias in [('tabm1','tabm1_width48'),('symmetric_mlp','symmetric_mlp_width48')]:
                selected[alias]=next(r.copy() for r in run_summary if r['model']==original and r['trial']==0 and r['status']=='COMPLETE')
        tabm_names=[n for n in ['tabm4','tabm8','tabm16'] if n in selected]
        tabm=max(tabm_names,key=lambda n:selected[n]['validation_policy']['value'])
        frozen=dict(family=family,models=selected,selected_tabm=tabm,training_events=len(cand['a']),complete_feedback_rows=len(x),training_pair_count=len(seen),test_generated=False,
            selection_basis='independent validation-friend markets only',config_sha256=sha256(ROOT/'configs/cpu_rebuild.json'))
        dump_json(ROOT/'audit'/f'selection_{family}.json',frozen)
        if family=='coordination':primary=frozen
    dump_json(ROOT/'audit'/'all_models_frozen_before_test.json',dict(families=order,test_generated=False,search_trials=16,frozen_additional_fits=len(all_trials)-16,
        complete=sum(t['status']=='COMPLETE' for t in all_trials),failed=sum(t['status']=='FAIL' for t in all_trials),pruned=0,
        selections={f:sha256(ROOT/'audit'/f'selection_{f}.json') for f in order}))

def _bootstrap(a,b,den,repeats,seed=17):
    rng=np.random.default_rng(seed);n=len(a);idx=rng.integers(n,size=(repeats,n));delta=(a-b)[idx].sum(1)/den[idx].sum(1)
    return np.quantile(delta,[.025,.975]).tolist()

def run_evaluation(config):
    evaluation_started=time.perf_counter()
    seed_everything(config['seed'],config['threads']);assert (ROOT/'audit'/'all_models_frozen_before_test.json').exists()
    freeze_path=ROOT/'audit'/'all_models_frozen_before_test.json';freeze=read_json(freeze_path)
    frozen_paths=['configs/cpu_rebuild.json','src/togetherplay/simulator.py','src/togetherplay/allocation.py','src/togetherplay/experiment.py','src/togetherplay/models.py','data/observable_features.npz','checkpoints/backbone/embeddings.npz']
    current_hashes={p:sha256(ROOT/p) for p in frozen_paths}
    if 'frozen_artifacts' in freeze:
        assert freeze['frozen_artifacts']==current_hashes,'Frozen evaluation input changed; create a separately labelled new experiment.'
    else:
        freeze['frozen_artifacts']=current_hashes;dump_json(freeze_path,freeze)
    d=Dataset();w=World(d,config);rows=[];pred_rows=[];decisions=[];contrasts=[]
    out=ROOT/'results'/'predictions';out.mkdir(parents=True,exist_ok=True)
    for family in config['families']:
        frozen=read_json(ROOT/'audit'/f'selection_{family}.json');models={n:load_model(ROOT/r['checkpoint']) for n,r in frozen['models'].items()};chosen=frozen['selected_tabm']
        seen=np.load(ROOT/'data'/'simulation'/family/'observed_train_pairs.npy')
        for regime,split in [('A','train'),('B','test')]:
            for market_id in range(config['market']['test_markets_per_regime']):
                c,roster=market_candidates(d,w,split,50000+(10000 if regime=='B' else 0)+market_id,config['market'],seen if regime=='A' else None)
                truth=w.execute(c,family,80000+config['families'].index(family)*2000+(1000 if regime=='B' else 0)+market_id);x=w.feature_matrix(c);budget=int(config['market']['budget_fraction']*len(roster))
                p={n:predict(m,x) for n,m in models.items()}
                # No-op has known deterministic value zero; use the same rule for all models.
                for values in p.values():values[c['a']==0]=0.
                specs={n:(n,'joint','greedy') for n in models}
                specs.update(personal_only=(chosen,'personal','greedy'),fixed_partner=(chosen,'fixed_partner','greedy'),invite_only=(chosen,'invite_only','greedy'),double_only=(chosen,'double_only','greedy'),milp=(chosen,'joint','milp'),no_recommendation=(chosen,'none','none'),oracle=(chosen,'joint','oracle'))
                archive=dict(**c,roster=roster,expected=truth['expected'],realized=truth['realized'],state=truth['state'])
                for name,values in p.items():archive['pred_'+name]=values
                for method,(name,mode,solver) in specs.items():
                    pol=frozen['models'][name]['validation_policy'];metadata={}
                    if solver=='none':ids=np.empty(0,np.int32)
                    elif solver=='milp':
                        scores=p[name].copy();scores[c['a']>=2]-=pol['penalty'];ids,metadata=exact(c,scores,budget)
                    elif solver=='oracle':ids,metadata=exact(c,truth['expected'],budget)
                    else:ids=greedy(c,p[name],budget,pol['alpha'],pol['penalty'],mode)
                    checked=validate_allocation(c,ids,budget);checked['assigned_users']=checked.pop('users');archive['selected_'+method]=ids
                    entry=dict(family=family,regime=regime,market=market_id,method=method,users=len(roster),candidates=len(c['a']),budget=budget,
                        expected_sum=float(truth['expected'][ids].sum(dtype=np.float64)),realized_sum=float(truth['realized'][ids].sum(dtype=np.float64)),joint_actions=int(np.sum(c['a'][ids]>=2)),
                        **checked,milp_gap=metadata.get('gap'),milp_success=metadata.get('success'))
                    rows.append(entry)
                np.savez_compressed(out/f'{family}_{regime}_market{market_id:03d}.npz',**archive)
                active=c['a']>0
                for name,values in p.items():
                    pred_rows.append(dict(family=family,regime=regime,market=market_id,model=name,rows=int(active.sum()),sum_abs_error=float(abs(values[active]-truth['expected'][active]).sum(dtype=np.float64)),sum_sq_error=float(np.square(values[active]-truth['expected'][active]).sum(dtype=np.float64))))
            print('EVALUATED',family,regime,flush=True)
            pd.DataFrame(rows).to_csv(ROOT/'results'/'market_metrics.csv',index=False)
            pd.DataFrame(pred_rows).to_csv(ROOT/'results'/'prediction_error_sums.csv',index=False)
    df=pd.DataFrame(rows);outrows=[]
    for (f,r,m),g in df.groupby(['family','regime','method']):
        outrows.append(dict(family=f,regime=r,method=m,markets=len(g),users=int(g.users.sum()),expected_net_per_user=g.expected_sum.sum()/g.users.sum(),realized_net_per_user=g.realized_sum.sum()/g.users.sum(),joint_actions=int(g.joint_actions.sum()),mean_exposures=float(g.exposures.mean())))
    pd.DataFrame(outrows).to_csv(ROOT/'results'/'main_comparison.csv',index=False)
    pdf=pd.DataFrame(pred_rows);errors=[]
    for (f,r,m),g in pdf.groupby(['family','regime','model']):errors.append(dict(family=f,regime=r,model=m,rows=int(g.rows.sum()),mae=g.sum_abs_error.sum()/g.rows.sum(),rmse=np.sqrt(g.sum_sq_error.sum()/g.rows.sum())))
    pd.DataFrame(errors).to_csv(ROOT/'results'/'prediction_metrics.csv',index=False)
    for family in config['families']:
        chosen=read_json(ROOT/'audit'/f'selection_{family}.json')['selected_tabm']
        for regime in ['A','B']:
            group=df[(df.family==family)&(df.regime==regime)];a=group[group.method==chosen].sort_values('market')
            for baseline in ['symmetric_mlp','plain_mlp','hgb','independent_ensemble','personal_only','fixed_partner']:
                b=group[group.method==baseline].sort_values('market')
                if len(b)!=len(a):continue
                mean=a.expected_sum.sum()/a.users.sum();base=b.expected_sum.sum()/b.users.sum();ci=_bootstrap(a.expected_sum.to_numpy(),b.expected_sum.to_numpy(),a.users.to_numpy(),config['joint']['bootstrap_resamples'])
                contrasts.append(dict(family=family,regime=regime,method=chosen,baseline=baseline,value=mean,baseline_value=base,difference=mean-base,relative_percent=100*(mean-base)/base if base else None,ci_low=ci[0],ci_high=ci[1],scope='Conditional paired-market bootstrap; fixed world/model seed, overlapping user rosters, not independent-user or multi-seed evidence'))
    pd.DataFrame(contrasts).to_csv(ROOT/'results'/'paired_contrasts.csv',index=False)
    dump_json(ROOT/'audit'/'evaluation_complete.json',dict(status='COMPLETED',test_generated=True,
        markets=len(config['families'])*2*config['market']['test_markets_per_regime'],method_market_rows=len(rows),model_market_prediction_rows=len(pred_rows),
        elapsed_seconds=time.perf_counter()-evaluation_started,selection_manifest_sha256=sha256(ROOT/'audit'/'all_models_frozen_before_test.json'),
        primary_analysis='coordination/B fixed before test',unit='synthetic expected net utility per all roster-user opportunities',prediction_metrics='active actions a>0; deterministic no-op values fixed at zero'))
    return outrows
