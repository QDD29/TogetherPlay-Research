"""Prespecified additional cohort; keep the original pilot and checkpoints separate."""
import argparse
import math
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from scipy import sparse
from single_round import ROOT, OUT, Cache, simulate, cohort, catalog, digest, read_json, read_jsonl, write_jsonl
from activeb.common import write_json, write_text, file_hash
from activeb.data import GENRES

FOLDER=OUT/'expanded500'
OFFICIAL=ROOT/'audits/official_mode_checks.json'


def prepare():
    old=read_jsonl(ROOT/'data/contexts.jsonl')
    if FOLDER.name=='expanded1000':
        old+=read_jsonl(OUT/'expanded500/contexts.jsonl')
    train_add,val_add,test_add=(300,50,150) if FOLDER.name=='expanded1000' else (224,31,132)
    large=FOLDER.name=='expanded3013'
    if large:
        train_add,val_add,test_add=2100,400,400
    seed=171000 if FOLDER.name=='expanded1000' else 170500
    excluded={c[r] for c in old for r in ('u','v')}
    old_focal={c['u'] for c in old}
    metadata={c['g']:c['game'] for c in old}
    official=read_json(OFFICIAL)
    games=np.array(sorted(int(g) for g,a in official.items() if a.get('single_player') and a.get('multiplayer')))
    source=ROOT.parent/'.togetherplay_work/baseline'
    with np.load(source/'checkpoints/backbone/embeddings.npz') as archive:
        em={k:archive[k] for k in ('users','games')}
    profile=np.load(source/'data/train_features.npz')['profile']
    z=np.load(source/'data/dense_capped2000/interactions.npz')
    own=sparse.csr_matrix((np.ones(len(z['game_index']),np.int32),z['game_index'],z['indptr']),shape=tuple(z['shape']))[:,games].toarray()
    with sqlite3.connect((ROOT/'data/qualification.sqlite3').resolve().as_uri()+'?mode=ro',uri=True) as db:
        edges=np.array(db.execute('SELECT user_id,friend_id FROM friendship ORDER BY user_id,friend_id').fetchall())
    rng=np.random.default_rng(seed)
    pool=list(map(int,rng.permutation([u for u in range(len(own)) if u not in excluded])[:800]))
    if large:
        seed=173013
        rng=np.random.default_rng(seed)
        f=sparse.csr_matrix((np.ones(len(edges),np.int32),edges.T),shape=(len(own),len(own)))
        eligible=(own>0)&((f@(own*np.array([u not in old_focal for u in range(len(own))])[:,None]))>=2)
        mm=np.array([any(len(catalog(dict(g=int(g),game=metadata[g],v=v),official))>=2 for v in (-1,1)) for g in games])
        pool=list(map(int,rng.permutation([u for u in range(len(own)) if u not in excluded and eligible[u].sum()>=5 and eligible[u,mm].sum()>=2])))
        history=[c for n in ('expanded500','expanded1000') for c in read_jsonl(OUT/n/'contexts.jsonl')]
        historical={(c['u'],c['g'],c['v']):c for c in history}
        seen={c[k] for c in history for k in ('u','v')}
        pool.sort(key=lambda u:u in seen)
    forbidden=set(pool)|old_focal
    friends={u:[] for u in pool}
    for u,v in edges:
        if u in friends and v not in forbidden:
            friends[u].append(int(v))
    multi=np.array([any(len(catalog(dict(g=int(g),game=metadata[g],v=v),official))>=2 for v in (-1,1)) for g in games])
    def persona(u,g):
        pr=np.random.default_rng(np.random.SeedSequence([17,u]))
        return dict(favorite_genres=[GENRES[j] for j in np.argsort(-profile[u])[:2]],
                    play_style=str(pr.choice(['cautious','balanced','adventurous'])),
                    role_preference=str(pr.choice(['lead','support','flexible'])),
                    coordination_tolerance=float(pr.uniform(.02,.98)),preferred_difficulty=str(pr.choice(['easy','normal'])),
                    social_preference=float(pr.uniform(.02,.98)),
                    synthetic_fields=['play_style','role_preference','coordination_tolerance','preferred_difficulty','social_preference'],
                    interest=1/(1+math.exp(-float(np.clip(em['users'][u]@em['games'][g],-40,40)))))
    contexts=[]
    users=[]
    for u in pool:
        vs=np.array(friends[u],int)
        ids=np.flatnonzero((own[u]>0)&(own[vs].sum(0)>=2))
        if len(ids)<5:
            continue
        order=np.argsort(-(em['games'][games[ids]]@em['users'][u]),kind='stable')
        strata=np.array_split(ids[order],3)
        if sum(min(n,int(multi[s].sum())) for n,s in zip((2,2,1),strata))<2:
            continue
        while True:
            selected=np.concatenate([rng.choice(s,n,replace=False) for n,s in zip((2,2,1),strata)])
            if multi[selected].sum()>=2:
                break
        split='train' if len(users)<train_add else 'validation' if len(users)<train_add+val_add else 'test'
        if large:
            split='test' if len(users)<test_add else 'validation' if len(users)<test_add+val_add else 'train'
            if split=='test':
                assert u not in {c['u'] for c in history}
        users.append(u)
        for i in selected:
            g=int(games[i])
            partners=rng.choice(vs[own[vs,i]>0],2,replace=False)
            for cond,v in zip(('solo','friend_a','friend_b'),[-1,*map(int,partners)]):
                c=dict(u=u,v=v,g=g,game=metadata[g],split=split,condition=cond,
                       block_id=f'expanded_{split}_u{u}_g{g}',personas={'u':persona(u,g)})
                if v>=0:
                    c['personas']['v']=persona(v,g)
                c['context_id']='new_'+digest(c)[:24]
                if large and (u,g,v) in historical:
                    prior=historical[u,g,v]
                    if c['personas']==prior['personas']:
                        c['context_id']=prior['context_id']
                contexts.append(c)
        if len(users)==train_add+val_add+test_add:
            break
    assert len(users)==train_add+val_add+test_add and len(contexts)==15*len(users)
    assert not set(users)&excluded and not set(users)&{c['v'] for c in contexts}
    counts=Counter()
    for c in contexts:
        counts['coordinator']+=1
        counts['player']+=len(catalog(c,official))*(1+(c['v']>=0))*(1+(c['split']=='test'))
    write_jsonl(FOLDER/'contexts.jsonl',contexts,True)
    write_json(FOLDER/'design.json',dict(seed=seed,users_by_split=[train_add,val_add,test_add],calls=counts,
        contexts_sha256=file_hash(FOLDER/'contexts.jsonl'),budget=dict(max_calls=sum(counts.values())+500,
        max_total_tokens=22000000 if FOLDER.name=='expanded1000' else 16000000)),True)
    print(counts,flush=True)


def generate(tail=0,replay=False):
    cs=read_jsonl(FOLDER/'contexts.jsonl')
    design=read_json(FOLDER/'design.json')
    assert design['contexts_sha256']==file_hash(FOLDER/'contexts.jsonl')
    official=read_json(OFFICIAL)
    cache=Cache(FOLDER,design['budget'],cache_only=replay)
    batches={}
    if tail:
        cs=cs[-tail:]
    with ThreadPoolExecutor(max_workers=96 if tail else 64 if FOLDER.name=='expanded1000' else 32) as pool:
        futures={pool.submit(simulate,c,official,cache,False):c['context_id'] for c in cs}
        try:
            for f in as_completed(futures):
                batches[futures[f]]=f.result()
                if len(batches)%500==0:
                    print('Completed contexts',len(batches),flush=True)
        finally:
            for f in futures:
                f.cancel()
    if not tail:
        write_jsonl(FOLDER/'new_observations.jsonl',[r for c in cs for r in batches[c['context_id']]],True)


def evaluate_expansion():
    from single_round_model import experiment,features,Scorer,score,torch
    from single_round_recommend import evaluate
    from single_round_ranking import main as rank
    fresh=read_jsonl(FOLDER/'contexts.jsonl')
    rows=read_jsonl(FOLDER/'new_observations.jsonl')
    by_id={c['context_id']:c for c in fresh}
    official=read_json(OFFICIAL)
    expected={(c['context_id'],m,i) for c in fresh for m in catalog(c,official)
              for i in range(1+int(c['split']=='test'))}
    actual={(r['context_id'],r['mode'],r['repeat']) for r in rows}
    assert actual==expected and len(actual)==len(rows)
    for r in rows:
        c=by_id[r['context_id']]
        assert len(r['answers'])==1+int(c['v']>=0)
        assert r['experience']==all(v['accept'] for v in r['answers'].values())*r['answers']['u']['satisfaction']
    old=OUT/'openai'
    kinds=('mlp','sum_unmodulated')
    previous=cohort()
    if FOLDER.name=='expanded1000':
        previous+=read_jsonl(OUT/'expanded500/contexts.jsonl')
        old=OUT/'expanded500/retrained'
    contexts=[c for c in previous if c['split']!='test']+fresh
    trainrows=[r for r in read_jsonl(old/'observations.jsonl') if r['split']!='test']+rows
    users={s:{c['u'] for c in contexts if c['split']==s} for s in ('train','validation','test')}
    sizes=([2176,419,400] if FOLDER.name=='expanded3013' else
           [600,100,150] if FOLDER.name=='expanded1000' else [300,50,132])
    assert list(map(len,users.values()))==sizes and len(set.union(*users.values()))==sum(sizes)
    emb_path=OUT/'backbones/neural.npz'
    with np.load(emb_path) as arc:
        em={k:arc[k] for k in ('users','games')}
    test=[r for r in rows if r['split']=='test']
    frozen=FOLDER/'frozen'
    write_jsonl(frozen/'observations.jsonl',test,True)
    for kind in kinds:
        frozen_source=OUT/'expanded1000/retrained' if FOLDER.name=='expanded3013' else old
        state=torch.load(frozen_source/'neural'/f'{kind}.pt',map_location='cpu',weights_only=True)
        model=Scorer(state['widths'],kind)
        model.load_state_dict(state['model'])
        model.eval()
        x=torch.tensor(np.stack([np.concatenate(features(by_id[r['context_id']],r['mode'],em)) for r in test]),
                       dtype=torch.float32)
        joint=torch.tensor([[by_id[r['context_id']]['v']>=0] for r in test])
        with torch.no_grad():
            out=model((x-state['mean'])/state['std'],joint)
            scores=score(out).tolist()
            probs=out[:,:,0].mean(1).tolist()
        write_jsonl(frozen/'neural'/f'{kind}_predictions.jsonl',
                   [dict(context_id=r['context_id'],mode=r['mode'],repeat=r['repeat'],score=s,participation=p)
                    for r,s,p in zip(test,scores,probs)])
        evaluate(frozen,kind,'neural',fresh)
    rank(frozen,fresh)
    trained=FOLDER/'retrained'
    write_jsonl(trained/'observations.jsonl',trainrows,True)
    experiment(trained,emb_path,context_rows=contexts,kinds=kinds)
    for kind in kinds:
        evaluate(trained,kind,'neural',contexts)
    rank(trained,contexts)
    write_json(FOLDER/'checks.json',dict(new_users=len({c['u'] for c in fresh}),independent_test_users=len(users['test']),
               train_users=len(users['train']),validation_users=len(users['validation']),pilot_users=len({c['u'] for c in previous if c['split']=='test'}),
               fresh_observations=len(rows),fresh_test_observations=len(test),complete=True))
    report()


def report():
    import json
    checks=read_json(FOLDER/'checks.json')
    calls=Counter()
    tokens=Counter()
    databases=sorted(FOLDER.glob('part-*/calls.sqlite')) if FOLDER.name=='expanded3013' else [FOLDER/'calls.sqlite']
    for database in databases:
        with sqlite3.connect(database) as db:
            for answer, in db.execute("SELECT answer FROM calls WHERE status='done'"):
                a=json.loads(answer)
                role=a['role']
                assert a['effort']==('high' if role=='coordinator' else 'medium')
                assert a['model_log']['server_model']=='gpt-6-luna'
                calls[role]+=1
                tokens.update(a['model_log']['usage'])
    assert calls==read_json(FOLDER/'design.json')['calls']
    size=FOLDER.name.removeprefix('expanded')
    lines=[f'# {size} 人扩容实验','',
           f"{checks['train_users']} 名目标玩家用于训练，{checks['validation_users']} 名用于验证。"
           f"{checks['independent_test_users']} 名新玩家构成主测试集，原 {checks['pilot_users']} 名先导测试玩家单独保留。"
           '所有新增玩家均有 5 款游戏，每款包含独玩及两名真实好友。新增测试安排各模拟两次。',
           '',f"正式响应（含缓存复用）：协调者 {calls['coordinator']:,} 次，玩家 {calls['player']:,} 次。"
           f"成功响应合计 {tokens['total_tokens']:,} token。新增 {checks['fresh_observations']:,} 条安排观测，"
           f"其中新测试观测 {checks['fresh_test_observations']:,} 条。",'',
           '## 端到端推荐','',
           '| 训练状态 | 模型 | HR@1 | HR@3 | NDCG@3 |','|---|---|---:|---:|---:|']
    for stage,label in [('frozen','旧权重'),('retrained','扩容重训')]:
        rank=read_json(FOLDER/stage/'neural/ranking_metrics.json')
        stat=rank['end_to_end']['scores']
        for key,name in [('final','四证据相加'),('mlp','普通 MLP'),('backbone','纯兴趣底座')]:
            lines.append(f"| {label} | {name} | {stat['1'][key][0]:.1%} | {stat['3'][key][0]:.1%} | "
                         f"{stat['3'][key][1]:.4f} |")
    lines+=['','## 重训模型分项','',
            '| 候选任务 | 有效组 | 四证据 HR@1 | MLP HR@1 | 四证据 NDCG@3 | MLP NDCG@3 |',
            '|---|---:|---:|---:|---:|---:|']
    for key,name in [('game','游戏'),('condition','玩伴情境'),('friend_same_mode','同玩法换好友'),
                     ('mode','固定玩伴选玩法'),('arrangement','固定游戏选安排')]:
        item=rank[key]
        a,b=item['scores']['1'],item['scores']['3']
        lines.append(f"| {name} | {item['n']} | {a['final'][0]:.1%} | {a['mlp'][0]:.1%} | "
                     f"{b['final'][1]:.4f} | {b['mlp'][1]:.4f} |")
    lines+=['','候选有并列预测时按均匀打破并列的期望计算。每组最优体验可以并列。'
            '排除只有一个候选或全部观测体验为零的组，各任务报告自己的分母。兴趣底座无法区分同一游戏的玩伴或玩法。'
            '部分玩法为官方多人模式类别，最终标签来自模拟玩家。区间按目标玩家配对重采样。',
            '','[旧权重排名](frozen/neural/ranking_metrics.json) · [重训排名与区间](retrained/neural/ranking_metrics.json) · '
            '[重训损失与效率](retrained/neural/results.json) · [完整性检查](checks.json)']
    write_text(FOLDER/f'{size}人正式结果.md','\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','generate','evaluate','replay'])
    parser.add_argument('--size',choices=[500,1000],type=int,default=500)
    parser.add_argument('--tail',type=int,default=0)
    args=parser.parse_args()
    FOLDER=OUT/f'expanded{args.size}'
    if args.stage in ('generate','replay'):
        generate(args.tail,args.stage=='replay')
    else:
        {'prepare':prepare,'evaluate':evaluate_expansion}[args.stage]()
