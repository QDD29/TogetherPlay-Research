"""Tune the 3,013-player rerankers with cached labels and player-level validation."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import product
import time

from single_round_model import OUT, Scorer, features, np, torch, F, score, regret
from single_round import cohort
from single_round_ranking import main as rank
from single_round_recommend import evaluate
from activeb.common import read_json, read_jsonl, write_json, write_jsonl


EXPERIMENT = OUT / 'expanded3013'
SOURCE = EXPERIMENT / 'retrained'
DESTINATION = EXPERIMENT / 'tuning'
KINDS = ('sum_unmodulated', 'mlp')
SEEDS = (17, 31, 59)


@dataclass(frozen=True)
class Config:
    hidden: int = 48
    lr: float = .002
    weight_decay: float = .01
    dropout: float = 0.
    experience_weight: float = 0.
    rank_weight: float = 0.
    rank_temperature: float = .15
    target_temperature: float = .15
    satisfaction_weight: float = 1.


def candidates():
    settings = [Config(hidden=h, lr=lr) for h, lr in product((32, 48, 96), (.001, .002, .004))]
    settings += [Config(hidden=h, lr=.003, dropout=.15, weight_decay=.02) for h in (48, 96, 160)]
    settings += [Config(hidden=h, lr=.003, dropout=.1, weight_decay=wd)
                 for h, wd in product((48, 96), (0., .08))]
    settings += [Config(hidden=h, lr=.003, experience_weight=.75, rank_weight=w)
                 for h, w in product((48, 96, 160), (0., .15))]
    settings += [Config(hidden=h, lr=.003, dropout=.1, rank_weight=.4) for h in (48, 96)]
    return settings


def context_index():
    rows = [c for c in cohort() if c['split'] != 'test']
    rows += read_jsonl(EXPERIMENT/'contexts.jsonl')
    return {c['context_id']:c for c in rows}


def player_lists(rows, contexts, device, require_gain=False):
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[contexts[row['context_id']]['u']].append(i)
    lists = [indices for indices in groups.values()
             if len(indices)>1 and (not require_gain or any(rows[i]['experience']>0 for i in indices))]
    widest = max(map(len,lists))
    padded = np.full((len(lists),widest),-1,dtype=np.int64)
    for i,indices in enumerate(lists):
        padded[i,:len(indices)] = indices
    indices = torch.as_tensor(padded,device=device)
    return indices.clamp_min(0),indices>=0


class Dataset:
    def __init__(self, rows, contexts, embeddings, device):
        self.rows=rows
        self.x=torch.tensor(np.stack([
            np.concatenate(features(contexts[r['context_id']],r['mode'],embeddings)) for r in rows
        ]),dtype=torch.float32,device=device)
        self.joint=torch.tensor([[contexts[r['context_id']]['v']>=0] for r in rows],device=device)
        self.y=torch.tensor([[r['joined'],r['satisfaction']] for r in rows],device=device)
        self.gain=self.y.prod(1)


class Validation:
    def __init__(self, data, contexts):
        self.data=data
        self.index,self.mask=player_lists(data.rows,contexts,data.x.device,require_gain=True)
        self.gains=data.gain[self.index].masked_fill(~self.mask,0)
        self.discount=torch.tensor([1.,1/np.log2(3),.5],device=data.x.device)
        self.ideal=(self.gains.topk(3).values*self.discount).sum(1)

    def measure(self, predicted):
        order=predicted[self.index].masked_fill(~self.mask,-torch.inf).topk(3).indices
        actual=self.gains.gather(1,order)
        maximum=self.gains.max(dim=1).values
        return float(((actual*self.discount).sum(1)/self.ideal).mean()),float(
            torch.isclose(actual[:,0],maximum,rtol=0,atol=1e-7).float().mean()),float(
            (predicted-self.data.gain).square().mean())


def model_for(widths,kind,cfg):
    return Scorer(widths,kind,hidden=cfg.hidden,dropout=cfg.dropout)


def fit(kind,cfg,seed,train,val,lists,widths,*,epochs=240,min_epochs=120,patience=48,check_every=3):
    torch.manual_seed(seed)
    model=model_for(widths,kind,cfg).to(train.x.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    joined=train.y[:,0]
    positive=joined.bool()
    index,mask=lists
    list_target=None
    if cfg.rank_weight:
        list_target=(train.gain[index]/cfg.target_temperature).masked_fill(~mask,-torch.inf).softmax(1)
    best=None
    best_epoch=0
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train()
        out=model(train.x,train.joint)[:,0]
        p,s=out.unbind(1)
        predicted=p*s
        loss=F.binary_cross_entropy(p,joined)+cfg.satisfaction_weight*F.mse_loss(s[positive],train.y[positive,1])
        if cfg.experience_weight:
            loss=loss+cfg.experience_weight*F.mse_loss(predicted,train.gain)
        if list_target is not None:
            logits=(predicted[index]/cfg.rank_temperature).masked_fill(~mask,-1e4)
            cross_entropy=-(list_target*logits.log_softmax(1)).sum(1).mean()
            loss=loss+cfg.rank_weight*cross_entropy
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch!=1 and epoch!=epochs and epoch%check_every:
            continue
        model.eval()
        with torch.no_grad():
            vs=score(model(val.data.x,val.data.joint))
            ndcg,hit,mse=val.measure(vs)
        key=(ndcg,hit,-mse)
        if best is None or key>best['key']:
            best=dict(kind=kind,config=asdict(cfg),seed=seed,epoch=epoch,key=key,
                      validation_ndcg=ndcg,validation_hr=hit,validation_mse=mse,
                      validation_scores=vs.detach().cpu(),
                      model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            best_epoch=epoch
        if epoch>=min_epochs and epoch-best_epoch>=patience:
            break
    best['seconds']=time.perf_counter()-start
    best['epochs_run']=epoch
    return best


def clean(trial):
    return {k:v for k,v in trial.items() if k not in ('model','key','validation_scores')}


def search(train,validation,contexts,widths):
    val=Validation(validation,contexts)
    lists=player_lists(train.rows,contexts,train.x.device)
    selected={}
    results={}
    for kind in KINDS:
        trials=[fit(kind,cfg,17,train,val,lists,widths) for cfg in candidates()]
        top=sorted(trials,key=lambda r:r['key'],reverse=True)[:4]
        # Probe two new weights around the best fixed configurations.
        refinements=[]
        for trial in top[:3]:
            cfg=Config(**trial['config'])
            for lr in (.7*cfg.lr,1.4*cfg.lr):
                refinements.append(fit(kind,replace(cfg,lr=lr),17,train,val,lists,widths))
        trials+=refinements
        shortlist=sorted(trials,key=lambda r:r['key'],reverse=True)[:4]
        repeats=[]
        for trial in shortlist:
            cfg=Config(**trial['config'])
            group=[trial]+[fit(kind,cfg,seed,train,val,lists,widths) for seed in SEEDS[1:]]
            repeats.append(group)
        # A single model deploys the fixed first seed from the strongest
        # configuration averaged over independent initializations.
        stable=max(repeats,key=lambda group:np.mean([r['validation_ndcg'] for r in group]))
        best_single=stable[0]

        def ensemble_quality(group):
            pred=torch.stack([r['validation_scores'] for r in group]).mean(0).to(train.x.device)
            return val.measure(pred)
        best_ensemble=max(repeats,key=lambda group:ensemble_quality(group)[0])
        selected[kind]={'single':[best_single], 'ensemble':best_ensemble}
        results[kind]=dict(screening=list(map(clean,trials)),
                           shortlist=[list(map(clean,g)) for g in repeats],
                           chosen_single=clean(best_single),
                           chosen_single_seed_mean_ndcg=float(np.mean([r['validation_ndcg'] for r in stable])),
                           chosen_ensemble=list(map(clean,best_ensemble)),
                           ensemble_validation=ensemble_quality(best_ensemble))
        print(kind, 'single', clean(best_single), 'ensemble validation', ensemble_quality(best_ensemble),flush=True)
    write_json(DESTINATION/'validation_search.json',results)
    return selected


def assess(test,selected,contexts,widths,mean,std,destination=DESTINATION):
    for variant in ('single','ensemble'):
        folder=destination/variant
        path=folder/'neural'
        path.mkdir(parents=True,exist_ok=True)
        write_jsonl(folder/'observations.jsonl',test.rows)
        metrics={}
        for kind in KINDS:
            group=selected[kind][variant]
            values=[]
            rank_scores=[]
            parameters=0
            for trial in group:
                cfg=Config(**trial['config'])
                model=model_for(widths,kind,cfg).to(test.x.device)
                model.load_state_dict(trial['model'])
                model.eval()
                parameters+=sum(p.numel() for p in model.parameters())
                with torch.no_grad():
                    prediction=model(test.x,test.joint)
                    values.append(prediction)
                    rank_scores.append(prediction[:,:,0].pow(trial.get('participation_exponent',1.))
                                       *prediction[:,:,1])
            member=torch.cat(values,dim=1)
            scores=torch.cat(rank_scores,dim=1).mean(1)
            p=member[:,:,0].mean(1)
            positive=test.y[:,0].bool()
            metrics[kind]=dict(parameters=parameters,regret=regret(test.rows,scores.tolist()),
                               brier=float(F.mse_loss(p,test.y[:,0])),
                               satisfaction_rmse=float(F.mse_loss(
                                   (score(member)/p.clamp_min(1e-8))[positive],test.y[positive,1]).sqrt()))
            torch.save(dict(widths=widths,kind=kind,mean=mean.cpu(),std=std.cpu(),
                            trials=[{**clean(r),'model':r['model']} for r in group]),path/f'{kind}.pt')
            write_jsonl(path/f'{kind}_predictions.jsonl',
                        [dict(context_id=r['context_id'],mode=r['mode'],repeat=r['repeat'],
                              score=s,participation=prob)
                         for r,s,prob in zip(test.rows,scores.tolist(),p.tolist())])
        rank(folder,list(contexts.values()))
        for kind in KINDS:
            evaluate(folder,kind,'neural',list(contexts.values()))
        write_json(path/'results.json',metrics)


def main(smoke=False, rank_ablation=False):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(1)
    all_rows=read_jsonl(SOURCE/'observations.jsonl')
    contexts=context_index()
    with np.load(OUT/'backbones/neural.npz') as archive:
        embeddings={k:archive[k] for k in ('users','games')}
    widths=[len(v) for v in features(contexts[all_rows[0]['context_id']],all_rows[0]['mode'],embeddings)]
    train,val=[Dataset([r for r in all_rows if r['split']==name],contexts,embeddings,device)
               for name in ('train','validation')]
    mean,std=train.x.mean(0),train.x.std(0).clamp_min(1e-5)
    for data in (train,val):
        data.x=(data.x-mean)/std
    if rank_ablation:
        check=Validation(val,contexts)
        lists=player_lists(train.rows,contexts,device)
        kind='sum_unmodulated'
        cfg=Config(**read_json(DESTINATION/'validation_search.json')[kind]['chosen_single']['config'])
        result={name:[clean(fit(kind,config,seed,train,check,lists,widths)) for seed in SEEDS]
                for name,config in [('unweighted',replace(cfg,rank_weight=0.)),('ranking',cfg)]}
        write_json(DESTINATION/'ranking_loss_ablation_validation.json',result)
        return
    if smoke:
        check=Validation(val,contexts)
        result=fit(KINDS[0],Config(rank_weight=.15),17,train,check,
                   player_lists(train.rows,contexts,device),widths)
        print(clean(result))
        return
    print(f'{device}: {len(train.rows)} training and {len(val.rows)} validation observations',flush=True)
    selected=search(train,val,contexts,widths)
    # Labels for the test split enter scoring only after selection is frozen.
    test=Dataset([r for r in all_rows if r['split']=='test'],contexts,embeddings,device)
    test.x=(test.x-mean)/std
    assess(test,selected,contexts,widths,mean,std)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--rank-ablation',action='store_true')
    args=parser.parse_args()
    main(args.smoke,args.rank_ablation)
