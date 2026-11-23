"""Held-out candidate reranking, using linear observed experience as gain."""
import math
from collections import defaultdict
from statistics import mean

import numpy as np
from single_round import OUT, cohort
from activeb.common import read_jsonl, write_json


def metrics(items, k):
    # Integrate uniformly over permutations within each predicted-score tie.
    best = max(rel for rel, _ in items)
    ideal = sum(rel / math.log2(i+2) for i, rel in
                enumerate(sorted((r for r, _ in items), reverse=True)[:k]))
    buckets = defaultdict(list)
    for rel, pred in items:
        buckets[pred].append(rel)
    miss, dcg, rank = 1., 0., 0
    for pred in sorted(buckets, reverse=True):
        bucket = buckets[pred]
        take = min(len(bucket), k-rank)
        negatives = sum(not math.isclose(rel,best,abs_tol=1e-10) for rel in bucket)
        miss *= math.comb(negatives,take)/math.comb(len(bucket),take)
        dcg += mean(bucket)*sum(1/math.log2(rank+i+2) for i in range(take))
        rank += take
        if rank == k:
            break
    return [1-miss, dcg/ideal]


def main(folder=None,context_rows=None):
    folder = folder or OUT/'openai'
    cs = {c['context_id']:c for c in (cohort() if context_rows is None else context_rows) if c['split']=='test'}
    obs = defaultdict(list)
    for r in read_jsonl(folder/'observations.jsonl'):
        if r['split']=='test':
            obs[r['context_id'],r['mode']].append(r)
    names = ['final','mlp','backbone']
    predictions = {}
    for name, kind in zip(names,['sum_unmodulated','mlp']):
        records=read_jsonl(folder/'neural'/f'{kind}_predictions.jsonl')
        predictions[name]={(r['context_id'],r['mode'],r['repeat']):r['score'] for r in records}
        assert len(records)==len(predictions[name])==sum(map(len,obs.values()))
    with np.load(OUT/'backbones/neural.npz') as archive:
        emb={name:archive[name] for name in ('users','games')}
    tasks=defaultdict(lambda:defaultdict(dict))
    def add(task,query,item,values):
        candidates=tasks[task][query]
        candidates[item]=np.maximum(candidates[item],values) if item in candidates else values
    for (cid,mode), rows in obs.items():
        c=cs[cid]
        u,g,condition=c['u'],c['g'],c['condition']
        assert sorted(r['repeat'] for r in rows)==[0,1]
        scores=[]
        for name in names[:2]:
            vals=[predictions[name][cid,mode,r['repeat']] for r in rows]
            assert max(vals)-min(vals)<1e-5
            scores.append(mean(vals))
        values=np.array([mean(r['experience'] for r in rows),*scores,float(emb['users'][u]@emb['games'][g])])
        add('game',(u,),g,values)
        add('condition',(u,g),condition,values)
        if condition!='solo':
            add('friend_same_mode',(u,g,mode),condition,values)
        add('mode',(u,g,condition),mode,values)
        add('arrangement',(u,g),(condition,mode),values)
        add('end_to_end',(u,),(g,condition,mode),values)
    report={}
    for task,queries in tasks.items():
        eligible=[(q,items) for q,items in queries.items() if len(items)>1 and max(v[0] for v in items.values())>0]
        result=dict(total=len(queries),single=sum(len(v)==1 for v in queries.values()),
                    zero=int(sum(len(v)>1 and max(a[0] for a in v.values())==0 for v in queries.values())),
                    n=len(eligible),users=len({q[0] for q,_ in eligible}),scores={})
        for k in (1,2,3):
            all_scores=np.array([[metrics([(v[0],v[j]) for v in items.values()],k) for j in (1,2,3)]
                                for _,items in eligible])
            result['scores'][k]=dict(zip(names,all_scores.mean(axis=0).tolist()))
            if context_rows is not None:
                # Cluster resampling preserves dependence among games of one player.
                owners=np.array([q[0] for q,_ in eligible])
                ids=np.unique(owners)
                rng=np.random.default_rng(17)
                draws=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2000)
                delta=all_scores[:,0]-all_scores[:,1]
                sums=np.array([delta[owners==u].sum(0) for u in ids])
                sizes=np.array([(owners==u).sum() for u in ids])
                ci=np.quantile((draws@sums)/(draws@sizes)[:,None],[.025,.975],axis=0)
                result.setdefault('final_minus_mlp_ci95',{})[k]=ci.tolist()
                if task=='end_to_end':
                    result.setdefault('per_player',{})[k]={str(q[0]):values.tolist()
                        for (q,_),values in zip(eligible,all_scores)}
            if k==1:
                diff=all_scores[:,0,0]-all_scores[:,1,0]
                result['hit_win_tie_loss']=[int(np.sum(diff>0)),int(np.sum(diff==0)),int(np.sum(diff<0))]
        report[task]=result
    write_json(folder/'neural/ranking_metrics.json',report)
    for task,r in report.items():
        print(task,r['total'],r['single'],r['zero'],r['n'],r['users'],r['scores'][1],r['scores'][3],r['hit_win_tie_loss'])


if __name__=='__main__':
    main()
