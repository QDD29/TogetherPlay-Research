"""Resumable bounded offline construction, frozen training, held-out evaluation."""
from __future__ import annotations
import math
import random
import os
import re
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import torch
from .common import SEED,canonical,digest,file_hash,read_json,read_jsonl,write_json,write_jsonl
from .data import load_pool,candidate_row
from .environment import settle
from .teacher import CachedTeacher
from .student import TrainConfig,train_student,load_student,predict_student
from .acquisition import acquisition_scores,select_batch
from .optimizer import optimize,full_teacher_oracle
from .diagnostics import model_conditions_report

CLASSES={'accept':0,'reject':1,'counteroffer':2}

def label_many(contexts,teacher,destination,workers=1):
    """Bounded independent-context I/O concurrency; model fits remain on CUDA.

    Each context has one worker and unique cache identities. No transport retry.
    Failed batches retain completed contexts; pending work is cancelled.
    """
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError('label_workers must be an integer from 1 through 8')
    if len({c['context_id'] for c in contexts}) != len(contexts):
        raise ValueError('Duplicate context in concurrent label batch')
    if workers == 1:
        return [row for c in contexts for row in label_context(c,teacher,destination)]
    completed={}
    iterator=iter(contexts)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={}
        def enqueue():
            c=next(iterator,None)
            if c is not None:
                pending[pool.submit(label_context,c,teacher,destination)]=c['context_id']
        for _ in range(workers): enqueue()
        try:
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    cid=pending.pop(future)
                    completed[cid]=future.result()
                    print(f'Labels: {len(completed)}/{len(contexts)} contexts complete',flush=True)
                for _ in done: enqueue()
        except BaseException:
            for future in pending: future.cancel()
            raise
    return [row for c in contexts for row in completed[c['context_id']]]

def strip_labels(row):
    return {k:row[k] for k in ('context_id','block_id','market_id','split','u','v','g','action','X_pre','Z_pre')}

def label_context(context,teacher,destination):
    rows=[]
    traces=[]
    for action in context['legal_actions']:
        trace=teacher.simulate(context,action)
        if trace['status']!='valid':
            write_json(Path(destination)/'invalid'/f"{context['context_id']}_{action}.json",trace,True)
            raise RuntimeError('Invalid teacher trace: not converted into a rejection or utility label')
        result=settle(context,action,trace['final_decisions'])
        first=trace['first_decisions']
        row=candidate_row(context,action)
        row.update({'y':float(result['y']),'state_name':result['state_name'],
                    'behavior':{r:CLASSES[first[r]['decision']] if r in first else -1 for r in ('u','v')},
                    'behavior_mask':{r:r in first for r in ('u','v')},
                    'label_source':trace.get('label_source',teacher.label_source),
                    'teacher_fingerprint':trace['teacher_fingerprint'],
                    'action_cache_key':trace['cache_key'], 'settlement':result})
        rows.append(row)
        traces.append({'context_id':context['context_id'],'action':action,'cache_key':trace['cache_key'],
                       'calls':trace['calls'],'tokens':trace['tokens'],
                       'first_decisions':first,'final_decisions':trace['final_decisions']})
    write_json(Path(destination)/'contexts'/f"{context['context_id']}.json",{'rows':rows,'traces':traces},True)
    return rows

def quality_report(rows):
    counts=Counter(CLASSES_INV[r['behavior'][role]] for r in rows for role in ('u','v') if r['behavior_mask'][role])
    return {'contexts':len({r['context_id'] for r in rows}),'rows':len(rows),'exposed_responses':sum(counts.values()),
            'first_response_counts':dict(counts),'observed_classes':len(counts),
            'state_counts':dict(Counter(r['state_name'] for r in rows)),
            'label_sources':sorted({r['label_source'] for r in rows}),
            'meaning':'Protocol diversity check, not human calibration; no forced class quota.'}

CLASSES_INV={v:k for k,v in CLASSES.items()}

def _fit(train,val,path,config,kind):
    path=Path(path)
    cfg={**config,'kind':kind}
    contract={'train':digest(train),'validation':digest(val),'config':cfg,
              'student_source':file_hash(Path(__file__).with_name('student.py'))}
    if (path/'fit_contract.json').exists() and read_json(path/'fit_contract.json')!=contract:
        raise RuntimeError(f'Existing model has different data/config/code: {path}; use fresh run version')
    write_json(path/'fit_contract.json',contract,True)
    if (path/'complete.json').exists():
        completion=read_json(path/'complete.json')
        if any(not (path/name).exists() or file_hash(path/name)!=sha for name,sha in completion.items()):
            raise RuntimeError('Completed model artifact checksum mismatch')
        return load_student(path,cfg['device'],cfg.get('smoke',False))
    model=train_student(train,val,path,TrainConfig(**cfg))
    write_json(path/'complete.json',{name:file_hash(path/name) for name in ('best.pt','provenance.json','training_log.json')},True)
    return model

def _training_feedback(rows):
    # Planner sees aggregate TRAINING evidence only; no teacher text or hidden test feedback.
    return {'training_contexts':len({r['context_id'] for r in rows}),
            'training_first_behavior_counts':quality_report(rows)['first_response_counts'],
            'mean_training_net_utility':sum(r['y'] for r in rows)/max(1,len(rows))}

def build_experiment(project,run,study,teacher,strategy,allow_generate):
    contexts,blocks,markets=load_pool(project)
    byid={c['context_id']:c for c in contexts}
    train_blocks=[b for b in blocks if b['split']=='train']
    train_contexts=[c for c in contexts if c['split']=='train']
    ex=study['experiment']
    total=int(ex['initial_blocks'])+int(ex['rounds'])*int(ex['blocks_per_round'])
    if total>len(train_blocks):
        raise ValueError('Acquisition exceeds available pool')
    initial_order=sorted(train_blocks,key=lambda b:b['block_id'])
    random.Random(SEED).shuffle(initial_order)
    initial=[b['block_id'] for b in initial_order[:ex['initial_blocks']]]
    write_json(run/'initial_selection.json',{'seed':SEED,'blocks':initial,'split':'train','selection':'seeded representative initialization'},True)
    selected=list(initial)
    train=[]
    def acquire(block_ids):
        selected_contexts=[byid[cid] for b in train_blocks if b['block_id'] in block_ids for cid in b['context_ids']]
        return label_many(selected_contexts,teacher,run/'labels',ex.get('label_workers',1))
    train.extend(acquire(initial))
    quality=quality_report(train)
    write_json(run/'audits/initial_teacher_quality.json',quality,True)
    gate=study['quality']
    if quality['exposed_responses']<gate['minimum_exposed_responses']:
        raise RuntimeError('Too few exposed first responses to assess teacher')
    if gate['require_multiple_behavior_classes'] and quality['observed_classes']<2:
        raise RuntimeError('Teacher quality gate: all first responses share one class. Inspect frozen pilot; no forced label balancing or automatic mass generation.')
    # Independently fixed validation/test labels. Test rows NEVER enter fit or planner.
    heldout=label_many([c for c in contexts if c['split'] in ('validation','test')],teacher,run/'labels',ex.get('label_workers',1))
    validation=[r for r in heldout if r['split']=='validation']
    test=[r for r in heldout if r['split']=='test']
    history=[]
    for round_index in range(ex['rounds']):
        stage=run/'acquisition'/f'round_{round_index:02d}'
        primary=_fit(train,validation,stage/'ptabm',study['training'],'ptabm')
        baseline=_fit(train,validation,stage/'mlp',study['training'],'mlp')
        remaining_contexts=[c for c in train_contexts if c['block_id'] not in selected]
        candidate_rows=[candidate_row(c,a) for c in remaining_contexts for a in c['legal_actions']]
        pred,pmet=predict_student(primary,candidate_rows,repeats=1)
        ref,rmet=predict_student(baseline,candidate_rows,repeats=1)
        scores=acquisition_scores(train_blocks,train_contexts,pred,ref,set(selected),study['training']['device'],study['training'].get('smoke',False))
        history.append(_training_feedback(train))
        signature=digest({'selected':selected,'scores':scores,'history':history,'strategy':strategy,'seed':SEED})
        selection_path=stage/'selection.json'
        if selection_path.exists():
            audit=read_json(selection_path)
            if audit['input_hash']!=signature:
                raise RuntimeError('Acquisition replay inputs changed')
            chosen=audit['selected']
        else:
            chosen,audit=select_batch(scores,ex['blocks_per_round'],strategy,round_index,teacher,history)
            audit['input_hash']=signature
            audit['candidate_split']='train'
            audit['acquired_before']=len(selected)
            audit['scoring_metrics']={'primary':pmet,'baseline':rmet}
            write_json(selection_path,audit,True)
        eligible={b['block_id'] for b in train_blocks}-set(selected)
        if len(chosen)!=ex['blocks_per_round'] or len(set(chosen))!=len(chosen) or not set(chosen)<=eligible:
            raise RuntimeError('Invalid/ineligible replay selection')
        # Validation estimates may be reported locally but never passed to planner.
        write_json(stage/'training_feedback.json',history[-1],True)
        train.extend(acquire(chosen))
        selected.extend(chosen)
        del primary,baseline
    order=lambda r:(r['context_id'],r['action'])
    datasets={'train':sorted(train,key=order),'validation':sorted(validation,key=order),'test':sorted(test,key=order)}
    for split,rows in datasets.items():
        write_jsonl(run/'dataset'/f'{split}.jsonl',rows,True)
    manifest={'seed':SEED,'strategy':strategy,'selected_train_blocks':selected,
              'dataset_hashes':{s:digest(rs) for s,rs in datasets.items()},
              'row_counts':{s:len(rs) for s,rs in datasets.items()},
              'teacher_fingerprint':digest(teacher.fingerprint),'label_source':teacher.label_source,
              'pool_manifest_hash':file_hash(Path(project)/'data/manifest.json'),
              'test_used_for_selection':False,'all_legal_actions_per_selected_context':True,
              'comparison_scope':'Equal selected-block budget; actual requests/tokens reported separately, not assumed equal.'}
    write_json(run/'dataset/frozen_manifest.json',manifest,True)
    write_json(run/'audits/teacher_quality.json',quality_report(train+validation+test),True)
    write_json(run/'audits/latest_budget.json',teacher.budget_status())
    historical_calls=historical_tokens=0
    for cid in {r['context_id'] for rs in datasets.values() for r in rs}:
        records=read_json(run/'labels/contexts'/f'{cid}.json')['traces']
        historical_calls+=sum(t['calls'] for t in records)
        historical_tokens+=sum(t['tokens'] for t in records)
    planner_calls=planner_tokens=0
    for i in range(ex['rounds']):
        record=read_json(run/'acquisition'/f'round_{i:02d}'/'selection.json')
        planner_calls+=record.get('planner',{}).get('calls',0)
        planner_tokens+=record.get('planner',{}).get('tokens',0)
    write_json(run/'audits/logical_generation_cost.json',{
        'player_calls_referenced':historical_calls,'player_tokens_referenced':historical_tokens,
        'planner_calls_referenced':planner_calls,'planner_tokens_referenced':planner_tokens,
        'total_calls_referenced':historical_calls+planner_calls,'total_tokens_referenced':historical_tokens+planner_tokens,
        'label_source':teacher.label_source,
        'meaning':'Historical calls needed by this dataset, including cache reuse. Not new charges this process; fixture tokens are estimates.'},True)
    return manifest

def load_dataset(run):
    manifest=read_json(run/'dataset/frozen_manifest.json')
    ds={s:read_jsonl(run/'dataset'/f'{s}.jsonl') for s in ('train','validation','test')}
    for s,rs in ds.items():
        if digest(rs)!=manifest['dataset_hashes'][s] or any(r['split']!=s for r in rs):
            raise RuntimeError('Frozen dataset corrupted')
    project=run.parents[1]
    if file_hash(project/'data/manifest.json')!=manifest['pool_manifest_hash']:
        raise RuntimeError('Frozen candidate pool changed')
    contexts,blocks,_=load_pool(project)
    selected=set(manifest['selected_train_blocks'])
    if not selected<={b['block_id'] for b in blocks if b['split']=='train'}:
        raise RuntimeError('Selected blocks are not all training blocks')
    for split,rs in ds.items():
        expected={(c['context_id'],a) for c in contexts if c['split']==split and (split!='train' or c['block_id'] in selected) for a in c['legal_actions']}
        actual=[(r['context_id'],r['action']) for r in rs]
        if len(actual)!=len(set(actual)) or set(actual)!=expected:
            raise RuntimeError('Frozen dataset lacks full legal-action/context coverage')
    return ds,manifest

def replay_dataset(project,run,teacher):
    ds,manifest=load_dataset(run)
    if digest(teacher.fingerprint)!=manifest['teacher_fingerprint']:
        raise RuntimeError('Teacher version differs from frozen data')
    contexts,_,_=load_pool(project)
    chosen={r['context_id'] for rows in ds.values() for r in rows}
    saved={(r['context_id'],r['action']):r for rs in ds.values() for r in rs}
    count=0
    for c in contexts:
        if c['context_id'] in chosen:
            rows=label_context(c,teacher,run/'labels')
            for r in rows:
                if r!=saved[(r['context_id'],r['action'])]:
                    raise RuntimeError('Recomputed settlement differs from frozen dataset')
                count+=1
    if teacher.calls!=0:
        raise RuntimeError('Replay unexpectedly generated calls')
    if count!=len(saved):
        raise RuntimeError('Replay did not visit every frozen row')
    report={'verified_action_rows':count,'new_calls':teacher.calls,'teacher_metrics':teacher.metrics,
            'settlement_recomputed':True,'label_source':manifest['label_source']}
    write_json(run/'audits/replay.json',report)
    return report

def train_final(run,study):
    ds,manifest=load_dataset(run)
    result={}
    for kind in study['models']:
        model=_fit(ds['train'],ds['validation'],run/'models'/kind,study['training'],kind)
        result[kind]={'parameters':model.provenance['scorer_parameters'],'device':model.provenance['device'],
                      'best_epoch':model.provenance['best_epoch']}
        del model
    write_json(run/'training_summary.json',{'models':result,'label_source':manifest['label_source']})
    return result

def metrics(rows,predictions,device='cuda',behavior_enabled=True):
    if len(rows)!=len(predictions) or any((r['context_id'],r['action'])!=(p['context_id'],p['action']) for r,p in zip(rows,predictions)):
        raise ValueError('Prediction alignment')
    actual=torch.tensor([r['y'] for r in rows],device=device)
    pred=torch.tensor([p['prediction'] for p in predictions],device=device)
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['context_id']].append(i)
    correct=[]; regrets=[]
    for ids in groups.values():
        ind=torch.tensor(ids,device=device)
        chosen=ind[pred[ind].argmax()]
        best=actual[ind].max()
        regrets.append(best-actual[chosen])
        correct.append(torch.isclose(actual[chosen],best,atol=1e-7).float())
    result={'rmse':float((pred-actual).square().mean().sqrt()),'context_top1':float(torch.stack(correct).mean()),
            'context_regret':float(torch.stack(regrets).mean()),'contexts':len(groups),'rows':len(rows)}
    if behavior_enabled:
        entries=[]
        for r,p in zip(rows,predictions):
            for role in ('u','v'):
                if r['behavior_mask'][role]:
                    entries.append((r['action'],role,r['behavior'][role],p['behavior_probabilities'][role]))
        def calc(es):
            if not es:return {'n':0}
            y=torch.tensor([e[2] for e in es],device=device)
            p=torch.tensor([e[3] for e in es],device=device).clamp_min(1e-8)
            one=torch.nn.functional.one_hot(y,3).float()
            return {'n':len(es),'accuracy':float((p.argmax(1)==y).float().mean()),
                    'nll':float(-p.gather(1,y[:,None]).log().mean()),'brier':float((p-one).square().sum(1).mean()),
                    'class_counts':dict(Counter(CLASSES_INV[e[2]] for e in es))}
        result['behavior']=calc(entries)
        result['behavior_by_action_role']={a+'_'+r:calc([e for e in entries if e[:2]==(a,r)]) for a,r in sorted({e[:2] for e in entries})}
    else:result['behavior']={'status':'not_evaluated_untrained_head'}
    return result

def evaluate(project,run,study):
    ds,manifest=load_dataset(run)
    _,_,markets=load_pool(project)
    rows=ds['test']
    device=study['training']['device']
    report={'label_source':manifest['label_source'],'seed':SEED,'models':{},
            'interpretation':'Fixture integration results are not LLM or human-quality evidence.' if manifest['label_source']=='deterministic_non_llm_fixture' else 'Frozen synthetic teacher evaluation; no real human calibration.',
            'decision_solver':'Exact CUDA enumeration of the original binary MILP feasible set; bounded small markets, no general-purpose GPU MILP claim.'}
    for kind in study['models']:
        model=load_student(run/'models'/kind,device,study['training'].get('smoke',False))
        predictions,timing=predict_student(model,[strip_labels(r) for r in rows],repeats=5)
        scores=metrics(rows,predictions,device,timing['behavior_head_trained'])
        joined=[dict(r,**{'prediction':p['prediction']}) for r,p in zip(rows,predictions)]
        decision=[]
        for market in markets:
            if market['split']!='test':continue
            rs=[r for r in joined if r['market_id']==market['market_id']]
            oracle=full_teacher_oracle(rs,market,device=device,smoke=study['training'].get('smoke',False))
            for method in ('greedy','milp'):
                allocation=optimize(rs,market['budget'],method,device=device,smoke=study['training'].get('smoke',False))
                allocation={k:v for k,v in allocation.items() if k!='selected'}
                allocation.update({'market_id':market['market_id'],'teacher_oracle_total':oracle['actual_total'],
                                   'regret':oracle['actual_total']-allocation['actual_total']})
                if allocation['regret'] < -1e-8:
                    raise RuntimeError('Student allocation exceeds exact oracle')
                decision.append(allocation)
        scores['allocation']={method:{'actual_total':sum(x['actual_total'] for x in decision if x['method']==method),
                                     'oracle_total':sum(x['teacher_oracle_total'] for x in decision if x['method']==method),
                                     'regret':sum(x['regret'] for x in decision if x['method']==method)} for method in ('greedy','milp')}
        write_jsonl(run/'results'/kind/'predictions.jsonl',predictions)
        write_json(run/'results'/kind/'metrics.json',scores)
        write_json(run/'results'/kind/'allocations.json',decision)
        write_json(run/'results'/kind/'timing.json',timing)
        conditioning=model_conditions_report(model,[strip_labels(r) for r in rows])
        write_json(run/'results'/kind/'conditioning.json',conditioning)
        report['models'][kind]={'rmse':scores['rmse'],'context_top1':scores['context_top1'],'context_regret':scores['context_regret'],
                                'behavior':scores['behavior'],'allocation':scores['allocation'],
                                'parameters':model.provenance['scorer_parameters'],'device':device}
        del model
    write_json(run/'results/summary.json',report)
    return report

def execute(project,study,provider,stage,strategy,allow_generate=False,experiment_id='v1'):
    project=Path(project)
    if stage not in ('run','generate','train','evaluate','replay'):
        raise ValueError('Unknown pipeline stage')
    if stage in ('train','evaluate','replay') and allow_generate:
        raise ValueError('Training/evaluation/replay must never enable teacher generation')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,48}',experiment_id):
        raise ValueError('experiment_id must be 1-48 letters, digits, underscores or hyphens')
    if allow_generate and provider['provider'] in ('openai','deepseek'):
        key_env=provider.get('api_key_env','OPENAI_API_KEY' if provider['provider']=='openai' else 'DEEPSEEK_API_KEY')
        if not os.environ.get(key_env):
            raise RuntimeError(f'{key_env} is not set; no request or budget reservation was created. Connect locally, then rerun.')
    # Stable directory and immutable run contract prevent accidental cross-teacher mixing.
    suffix='' if experiment_id=='v1' else '_'+experiment_id
    run=project/'runs'/f"{provider['provider']}_{strategy}{suffix}"
    contract={'study':study,'provider':{k:v for k,v in provider.items() if k not in ('cache_only','allow_generate','allow_cloud')},
              'strategy':strategy,'data_manifest':file_hash(project/'data/manifest.json')}
    write_json(run/'run_contract.json',contract,True)
    config={**provider,'allow_generate':bool(allow_generate),'cache_only':not allow_generate,
            'allow_cloud':bool(allow_generate and provider['provider'] in ('openai','deepseek'))}
    cache=project/'cache'/provider['provider']
    if experiment_id!='v1':cache=cache/experiment_id
    teacher=CachedTeacher(config,cache)
    if stage=='replay':return replay_dataset(project,run,teacher)
    if stage in ('generate','run'):
        manifest=build_experiment(project,run,study,teacher,strategy,allow_generate)
        write_json(run/'audits/generation_session.json',{'metrics':teacher.metrics,'persistent_budget':teacher.budget_status(),
                                                       'provider':provider['provider'],'label_source':teacher.label_source})
        if stage=='generate':return {'frozen_dataset':manifest,'teacher_metrics':teacher.metrics,'budget':teacher.budget_status()}
    if stage in ('train','run'):
        training=train_final(run,study)
        if stage=='train':return training
    return evaluate(project,run,study)
