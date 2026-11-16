"""Explicit stages: prepare, generate once, verify offline, train on CUDA, report."""
import sys
sys.dont_write_bytecode = True
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(p)
def jsonlines(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in value),encoding='utf-8');temp.replace(p)

def generate(args):
    from planb.data import load_contexts,pre_features
    from planb.environment import legal_actions,settle,rule_decisions
    from planb.teacher import CachedTeacher,digest
    contexts=load_contexts(ROOT/'data/contexts.jsonl')
    if args.limit: contexts=contexts[:args.limit]
    config=read(ROOT/args.config);config['cache_only']=not args.allow_generate
    teacher=CachedTeacher(config,ROOT/'cache/teacher')
    output=ROOT/'labels';output.mkdir(exist_ok=True)
    records=[];invalid=[];action_counts=collections.Counter();state_counts=collections.Counter()
    behavior=collections.Counter();retries=0;unavailable_accepts=0;total_accepts=0
    frozen_cost={'calls':0,'tokens':0,'seconds':0.0}
    started=time.perf_counter()
    for ci,c in enumerate(contexts):
        frozen=digest(c)
        for action in legal_actions(c):
            trace=teacher.simulate(c,action)
            for key in frozen_cost:frozen_cost[key]+=trace.get(key,0)
            assert digest(c)==frozen,'Teacher mutated initial snapshot'
            dump(output/'traces'/f'{trace["cache_key"]}.json',trace)
            if trace['status']!='valid':
                invalid.append({'context_id':c['context_id'],'action':action,'trace':trace['cache_key']})
                continue
            outcome=settle(c,action,trace['final_decisions'])
            assert outcome==settle(c,action,trace['final_decisions'])
            baseline=settle(c,action,rule_decisions(c,action))
            record={k:c[k] for k in ('context_id','market_id','split','u','v','g')}
            record.update(action=action,X_pre=pre_features(c,action),**{k:outcome[k] for k in
                ('y','state','experiences','feedback_mask','cost','exposure_units','components')},
                rule_y=baseline['y'],rule_state=baseline['state'],trace_key=trace['cache_key'],snapshot_hash=frozen)
            records.append(record);action_counts[action]+=1;state_counts[str(outcome['state'])]+=1
            for d in trace['final_decisions']:
                behavior[d['decision']]+=1
                if d['decision']=='accept':
                    total_accepts+=1
                    unavailable_accepts+=int(d['slot'] not in c['personas'][d['role']]['availability'])
            retries+=sum(max(0,len(r['attempts'])-1) for r in trace['rounds'])
        if (ci+1)%10==0 or ci+1==len(contexts):
            print(json.dumps({'phase':'generate' if args.allow_generate else 'replay','contexts':ci+1,
                'total_contexts':len(contexts),'valid_rows':len(records),'invalid_rows':len(invalid),
                'new_calls':teacher.calls,'seconds':round(time.perf_counter()-started,2)}),flush=True)
    report=dict(status='PASS' if not invalid else 'PARTIAL',contexts=len(contexts),rows=len(records),invalid=invalid,
        action_counts=dict(action_counts),state_counts=dict(state_counts),behavior_counts=dict(behavior),
        schema_repair_calls=retries,accepted_response_count=total_accepts,unavailable_accepts=unavailable_accepts,
        teacher_fingerprint=digest(teacher.fingerprint),teacher_metrics=teacher.metrics,frozen_generation_cost=frozen_cost,
        seconds=time.perf_counter()-started,seed=17,context_file_sha256=sha(ROOT/'data/contexts.jsonl'),
        scope='one frozen synthetic outcome per action; not calibrated human behavior')
    if args.limit:
        jsonlines(output/f'pilot_{args.limit}.jsonl',records);dump(ROOT/f'audits/pilot_{args.limit}.json',report)
    elif args.allow_generate:
        dest=output/'actions.jsonl'
        if dest.exists():assert rows(dest)==records,'Refusing changed frozen labels'
        else:jsonlines(dest,records)
        report['labels_sha256']=sha(dest);dump(ROOT/'audits/generation.json',report)
    else:
        assert not invalid and rows(output/'actions.jsonl')==records
        assert teacher.calls==0,'Offline replay made LLM calls'
        report['labels_sha256']=sha(output/'actions.jsonl');dump(ROOT/'audits/cache_replay.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if invalid:raise RuntimeError('Invalid teacher rows retained; training blocked until complete action groups exist')

def train(args):
    from planb.student import TrainConfig,train_student,train_baselines,predict_baseline
    from planb.evaluation import evaluate_student,evaluate_markets,regression_metrics
    import torch
    assert torch.cuda.is_available(),'Formal student fitting requires CUDA'
    label_path=ROOT/'labels/actions.jsonl';data=rows(label_path)
    assert read(ROOT/'audits/generation.json')['status']=='PASS'
    trainrows=[r for r in data if r['split']=='train'];val=[r for r in data if r['split']=='validation']
    test=[r for r in data if r['split'] in ('test_A','test_B')]
    market_data=read(ROOT/'data/markets.json')
    markets=market_data if isinstance(market_data,list) else market_data['markets']
    markets=[m for m in markets if m['split'] in ('test_A','test_B')]
    assert {r['market_id'] for r in test}=={m['market_id'] for m in markets},'Missing test markets'
    experiments=read(ROOT/'configs/experiments.json')
    out=ROOT/'results';out.mkdir(exist_ok=True)
    frozen=dict(seed=17,labels_sha256=sha(label_path),experiments=experiments,
        code_sha256={p.name:sha(p) for p in sorted((ROOT/'planb').glob('*.py'))},device=torch.cuda.get_device_name(),torch=torch.__version__)
    protocol=out/'training_protocol.json'
    if protocol.exists():assert read(protocol)==frozen,'Protocol changed after freeze'
    else:dump(protocol,frozen)
    summaries=[]
    for name,options in experiments['variants'].items():
        dest=out/name
        if (dest/'complete.json').exists():
            summaries.append(read(dest/'complete.json'));continue
        config=TrainConfig(**experiments['common'],**options)
        print(json.dumps({'phase':'training','variant':name,'device':'cuda','seed':17}),flush=True)
        model=train_student(trainrows,val,dest,config)
        fit=model.provenance
        result=evaluate_student(model,test,dest)
        allocation=evaluate_markets(result['predictions'],markets,dest)
        summary={'variant':name,'fit':fit,'by_split':result['by_split'],'inference':result['inference'],
                 'allocation':{k:v for k,v in allocation.items() if k!='markets'}}
        dump(dest/'complete.json',summary);summaries.append(summary)
        del model;torch.cuda.empty_cache()
    baseline=train_baselines(trainrows)
    for name in ('global_mean','action_mean'):
        pred=predict_baseline(baseline,test,name)
        predrows=[{**{k:r[k] for k in ('context_id','market_id','split','u','v','g','action','y','cost','experiences','state')},'prediction':float(p)} for r,p in zip(test,pred)]
        dest=out/name
        allocation=evaluate_markets(predrows,markets,dest)
        metrics={s:regression_metrics([r for r in predrows if r['split']==s]) for s in ('test_A','test_B')}
        dump(dest/'metrics.json',metrics);jsonlines(dest/'predictions.jsonl',predrows)
        summaries.append({'variant':name,'by_split':metrics,'allocation':{k:v for k,v in allocation.items() if k!='markets'}})
    rulepred=[{**r,'prediction':r['rule_y']} for r in test]
    rulealloc=evaluate_markets(rulepred,markets,out/'rule_policy')
    dump(out/'summary.json',{'status':'PASS','variants':summaries,'rule_policy':rulealloc,
        'HGB':'not_run_CPU_model_constraint','P_TabM':'optional_followup_not_claimed',
        'seed':17,'formal_device':'cuda','labels_sha256':sha(label_path)})
    print(json.dumps({'phase':'training_complete','status':'PASS','variants':len(summaries)}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','generate','replay','train'])
    p.add_argument('--config',default='configs/local.json');p.add_argument('--allow-generate',action='store_true')
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.stage=='prepare':
        from planb.data import build_dataset
        print(build_dataset(ROOT/'data'))
    elif a.stage in ('generate','replay'):
        if a.stage=='replay' and a.allow_generate:raise ValueError('Replay is cache-only')
        generate(a)
    elif a.stage=='train':train(a)

if __name__=='__main__':main()
