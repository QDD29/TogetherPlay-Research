"""Rank frozen candidates without API access; evaluate grouped held-out predictions."""
import argparse
from collections import defaultdict
from single_round_model import (ROOT, OUT, MODES, Scorer, cohort, features, np, torch,
                                read_jsonl, write_json)
from single_round import catalog
from activeb.common import read_json


def recommend(folder,kind,user,backbone):
    state=torch.load(folder/backbone/f'{kind}.pt',map_location='cpu',weights_only=True)
    model=Scorer(state['widths'],kind)
    model.load_state_dict(state['model'])
    model.eval()
    contexts=[c for c in cohort() if c['u']==user]
    if not contexts:
        raise ValueError('User not present in frozen candidate set')
    official=read_json(ROOT/'audits/official_mode_checks.json')
    embeddings=None if backbone=='lightgcn' else np.load(OUT/'backbones'/f'{backbone}.npz')
    options=[(c,m) for c in contexts for m in catalog(c,official)]
    x=torch.tensor(np.stack([np.concatenate(features(c,m,embeddings)) for c,m in options]),dtype=torch.float)
    joint=torch.tensor([[c['v']>=0] for c,m in options])
    with torch.no_grad():
        output=model((x-state['mean'])/state['std'],joint)
    best={}
    for (c,m),o in zip(options,output):
        value=float(o.prod(-1).mean())
        if c['g'] not in best or best[c['g']]['score']<value:
            best[c['g']]=dict(game=c['game']['name'],condition=c['condition'],friend=c['v'],
                              mode=m,score=value,participation=float(o[:,0].mean()))
    return sorted(best.values(),key=lambda a:-a['score'])


def evaluate(folder,kind,backbone,context_rows=None):
    path=folder/backbone
    obs=read_jsonl(folder/'observations.jsonl')
    pred=read_jsonl(path/f'{kind}_predictions.jsonl')
    by_key={(p['context_id'],p['mode'],p['repeat']):p for p in pred}
    grouped=defaultdict(lambda:defaultdict(list))
    cs={c['context_id']:c for c in (cohort() if context_rows is None else context_rows)}
    for row in obs:
        if row['split']!='test':
            continue
        key=(row['context_id'],row['mode'],row['repeat'])
        grouped[row['block_id']][(cs[key[0]]['condition'],key[1])].append(
            [row['experience'],by_key[key]['score'],row['net'],
             by_key[key]['score']-.35*by_key[key]['participation']-(.025 if cs[key[0]]['v']<0 else .031)])
    blocks=[]
    fixed_errors=[]
    net_errors=[]
    for block,group in grouped.items():
        arr={key:np.mean(value,axis=0) for key,value in group.items()}
        choice=max(arr,key=lambda k:arr[k][1])
        for condition,m in arr:
            if condition=='friend_a' and ('friend_b',m) in arr:
                delta=arr['friend_b',m]-arr['friend_a',m]
                fixed_errors.append((delta[0]-delta[1])**2)
                net_errors.append((delta[2]-delta[3])**2)
        blocks.append(dict(block=block,choice=choice,regret=float(max(v[0] for v in arr.values())-arr[choice][0]),
                           mean_experience=float(arr[choice][0]),score=float(arr[choice][1])))
    lookup={c['block_id']:c['u'] for c in cs.values()}
    users=defaultdict(list)
    for b in blocks:
        users[lookup[b['block']]].append(b)
    rng=np.random.default_rng(17)
    ids=list(users)
    intervals=[np.mean([b['regret'] for u in rng.choice(ids,len(ids),replace=True) for b in users[u]])
               for _ in range(2000)]
    write_json(path/f'{kind}_grouped.json',dict(blocks=blocks,regret_ci95=np.quantile(intervals,[.025,.975]).tolist(),
        fixed_mode_friend_delta_rmse=float(np.sqrt(np.mean(fixed_errors))),matched_contrasts=len(fixed_errors),
        fixed_mode_friend_net_delta_rmse=float(np.sqrt(np.mean(net_errors))),
        top1_game_experience=float(np.mean([max(bs,key=lambda b:b['score'])['mean_experience'] for bs in users.values()]))))


if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixture',action='store_true')
    parser.add_argument('--user',type=int)
    parser.add_argument('--kind',default='evidence')
    parser.add_argument('--backbone',default='lightgcn',choices=['lightgcn','empirical','neural'])
    args=parser.parse_args()
    folder=OUT/('fixture' if args.fixture else 'openai')
    if args.user is None:
        evaluate(folder,args.kind,args.backbone)
    else:
        print(json.dumps(recommend(folder,args.kind,args.user,args.backbone),ensure_ascii=True,indent=2))
