"""Fixed-seed search with staged screening and validation-only score blending."""
import time
from dataclasses import asdict

from activeb.common import read_json, read_jsonl, write_json
from tune_single_round import (
    Config, Dataset, DESTINATION, KINDS, OUT, SOURCE, Validation, assess, candidates,
    clean, context_index, features, fit, model_for, np, player_lists, torch,
)


SEED = 17
OUTPUT = DESTINATION.parent/'tuning_large_seed17'
NARROW = (16, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256)
EXPONENTS = (.35, .5, .7, .85, 1., 1.2, 1.5, 2.)
PHASES = ((512, 72, 6), (96, 180, 6), (24, 360, 3))


def log_sample(low, high, q):
    return float(low*(high/low)**q)


def breadth(q):
    return Config(
        hidden=NARROW[min(int(q[0]*len(NARROW)),len(NARROW)-1)],
        lr=log_sample(.0007,.013,q[1]),
        weight_decay=0. if q[2]<.15 else log_sample(.0001,.28,q[2]),
        dropout=0. if q[3]<.20 else float(.44*q[3]),
        experience_weight=0. if q[4]<.25 else log_sample(.03,3.,q[4]),
        rank_weight=0. if q[5]<.14 else log_sample(.025,2.,q[5]),
        rank_temperature=log_sample(.045,.45,q[6]),
        target_temperature=log_sample(.045,.38,q[7]),
        satisfaction_weight=log_sample(.35,3.,q[8]),
    )


def neighborhood(q, prior):
    hidden = NARROW.index(prior.hidden)
    return Config(
        hidden=NARROW[int(np.clip(hidden+int(q[0]*7)-3,0,len(NARROW)-1))],
        lr=prior.lr*log_sample(.45,2.1,q[1]),
        weight_decay=max(prior.weight_decay,.001)*log_sample(.12,10.,q[2]),
        dropout=float(np.clip(prior.dropout+(q[3]-.5)*.35,0,.45)),
        experience_weight=0. if q[4]<.25 else log_sample(.05,2.,q[4]),
        rank_weight=max(prior.rank_weight,.05)*log_sample(.18,4.5,q[5]),
        rank_temperature=log_sample(.065,.3,q[6]),
        target_temperature=log_sample(.065,.3,q[7]),
        satisfaction_weight=log_sample(.5,2.,q[8]),
    )


def configurations(prior):
    configs=list(dict.fromkeys([prior,*candidates()]))
    samples=torch.quasirandom.SobolEngine(9,scramble=True,seed=SEED).draw(512).numpy()
    broad_count=384
    for q in samples[:broad_count]:
        configs.append(breadth(q))
    for q in samples[broad_count:]:
        if len(configs)==512:
            break
        configs.append(neighborhood(q,prior))
    assert len(configs)==len(set(configs))==512
    return configs


def priority(trial):
    return trial['validation_ndcg'],trial['validation_hr'],-trial['validation_mse']


def fit_phase(kind,configs,budget,val_every,train,val,lists,widths,path):
    log=read_json(path) if path.exists() else []
    assert [r['config'] for r in log]==[asdict(c) for c in configs[:len(log)]]
    for i,cfg in enumerate(configs[len(log):],start=len(log)+1):
        trial=fit(kind,cfg,SEED,train,val,lists,widths,epochs=budget,
                  min_epochs=budget,check_every=val_every)
        log.append(clean(trial))
        if i%32==0 or i==len(configs):
            write_json(path,log)
            print(f'{kind} {budget} epochs: {i}/{len(configs)}, '
                  f'best validation NDCG@3 {max(t["validation_ndcg"] for t in log):.6f}',flush=True)
    return sorted(log,key=priority,reverse=True)


def keep_prior(log,count,prior):
    keep=[Config(**r['config']) for r in log[:count]]
    if prior not in keep:
        keep[-1]=prior
    return keep


def finalists(kind,log,prior,train,val,lists,widths):
    fitted=[]
    for cfg in keep_prior(log,24,prior):
        trial=fit(kind,cfg,SEED,train,val,lists,widths,epochs=360,min_epochs=360)
        fitted.append(trial)
    return fitted


def choose(kind,models,val,widths):
    pool=[]
    model_count=len(models)
    for i,trial in enumerate(models):
        model=model_for(widths,kind,Config(**trial['config'])).to(val.data.x.device)
        model.load_state_dict(trial['model'])
        model.eval()
        with torch.no_grad():
            pred=model(val.data.x,val.data.joint)[:,0]
        p,s=pred.unbind(1)
        items=[]
        for alpha in EXPONENTS:
            values=p.pow(alpha)*s
            ndcg,hr,mse=val.measure(values)
            items.append(dict(index=i,scores=values,alpha=alpha,quality=(ndcg,hr,-mse)))
        pool.extend(items)
    assert len(pool)==model_count*len(EXPONENTS)
    best=max(pool,key=lambda it:it['quality'])
    vanilla=max((it for it in pool if it['alpha']==1.),key=lambda it:it['quality'])
    blended=[best]
    total=best['scores']
    while len(blended)<4:
        used={item['index'] for item in blended}
        candidates_list=[]
        for item in pool:
            if item['index'] in used:
                continue
            joined=(total+item['scores'])/(len(blended)+1)
            ndcg,hr,mse=val.measure(joined)
            candidates_list.append(((ndcg,hr,-mse),item))
        quality,winner=max(candidates_list,key=lambda pair:pair[0])
        if quality[0]<=val.measure(total/len(blended))[0]+1e-7:
            break
        blended.append(winner)
        total=total+winner['scores']

    def records(items):
        return [{**models[it['index']],'participation_exponent':it['alpha']} for it in items]

    selected={'single':records([best]),'ensemble':records(blended)}
    stage_info=dict(single_validation=best['quality'],product_validation=vanilla['quality'],
                    ensemble_validation=val.measure(total/len(blended)),
                    product_model=clean(records([vanilla])[0]),
                    single_model=clean(selected['single'][0]),
                    blend_models=[clean(r) for r in selected['ensemble']],
                    score_calibration_cases=len(pool))
    return selected,stage_info


def main():
    start=time.perf_counter()
    torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    rows=read_jsonl(SOURCE/'observations.jsonl')
    contexts=context_index()
    with np.load(OUT/'backbones/neural.npz') as archive:
        embeddings={k:archive[k] for k in ('users','games')}
    widths=[len(v) for v in features(contexts[rows[0]['context_id']],rows[0]['mode'],embeddings)]
    train,val=[Dataset([r for r in rows if r['split']==label],contexts,embeddings,device)
               for label in ('train','validation')]
    mean,std=train.x.mean(0),train.x.std(0).clamp_min(1e-5)
    for data in (train,val):
        data.x=(data.x-mean)/std
    validation=Validation(val,contexts)
    lists=player_lists(train.rows,contexts,device)
    prior=read_json(DESTINATION/'validation_search.json')
    selection={}
    summary={}
    for kind in KINDS:
        setup=Config(**prior[kind]['chosen_single']['config'])
        configs=configurations(setup)
        folder=OUTPUT/'search'/kind
        for i,(count,budget,val_every) in enumerate(PHASES,1):
            assert len(configs)==count
            log=fit_phase(kind,configs,budget,val_every,train,validation,lists,widths,
                          folder/f'phase_{i}.json')
            if i<len(PHASES):
                configs=keep_prior(log,PHASES[i][0],setup)
        models=finalists(kind,log,setup,train,validation,lists,widths)
        selection[kind],summary[kind]=choose(kind,models,validation,widths)
        print(kind, 'validation selection',summary[kind],flush=True)
    write_json(OUTPUT/'validation_selection.json',dict(seed=SEED,device=device,phases=PHASES,
               search_seconds=time.perf_counter()-start,models=summary))
    test=Dataset([r for r in rows if r['split']=='test'],contexts,embeddings,device)
    test.x=(test.x-mean)/std
    assess(test,selection,contexts,widths,mean,std,destination=OUTPUT)


if __name__=='__main__':
    main()
