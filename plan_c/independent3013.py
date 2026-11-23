"""Independent cohort with disjoint shards and exact-key historical response reuse."""
import argparse
import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import expanded500 as base
from single_round import OUT,ROOT,Cache,simulate,catalog,read_json,read_jsonl,write_jsonl
from activeb.common import write_json,file_hash,write_text

P=OUT/'expanded3013'
SHARDS=48
base.FOLDER=P

def shard(i):
    return P/f'part-{i:02d}'

class Inventory:
    def __init__(self,history):
        self.history=history
        self.hits={}
        self.count=Counter()
    def call(self,role,payload,fields,fixture):
        key,_,_=Cache.request(role,payload,fields,fixture)
        self.count[role]+=1
        if key in self.history:
            self.hits[key]=self.history[key]
            return json.loads(self.hits[key])['value']
        return {'mode':payload['options'][0]} if role=='coordinator' else {'accept':False,'satisfaction':0.}

def plan():
    base.prepare()
    cs=read_jsonl(P/'contexts.jsonl')
    official=read_json(base.OFFICIAL)
    history={}
    for name in ('expanded500','expanded1000'):
        with sqlite3.connect(OUT/name/'calls.sqlite') as db:
            history.update(db.execute("select id,answer from calls where status='done'"))
    totals=Counter()
    for i in range(SHARDS):
        inv=Inventory(history)
        for c in cs[i::SHARDS]:
            simulate(c,official,inv,False)
        cache=Cache(shard(i))
        with cache.db:
            cache.db.executemany("insert or ignore into calls values(?,'done',?)",inv.hits.items())
        cache.db.close()
        hits=Counter(json.loads(a)['role'] for a in inv.hits.values())
        pending=inv.count-hits
        write_json(shard(i)/'plan.json',dict(expected=inv.count,reuse=hits,pending=pending),True)
        totals.update(pending)
    old=read_jsonl(OUT/'openai/observations.jsonl')
    design=read_json(P/'design.json')
    result=dict(pending=totals,new_cohort_required=design['calls'],
                reused_player_and_proposal_calls=sum(design['calls'].values())-totals.total(),
                original_113_observations=len(old),original_113_calls=2353,
                allocated_users=dict(train=2176,validation=419,new_test=400,pilot=18))
    write_json(P/'preflight.json',result,True)
    print(result,flush=True)

def run():
    cs=read_jsonl(P/'contexts.jsonl')
    assert file_hash(P/'contexts.jsonl')==read_json(P/'design.json')['contexts_sha256']
    official=read_json(base.OFFICIAL)
    def run_part(i):
        folder=shard(i)
        if (folder/'rows.jsonl').exists():
            return
        n=sum(read_json(folder/'plan.json')['pending'].values())
        cache=Cache(folder,dict(max_calls=n+100,max_total_tokens=6000000))
        with ThreadPoolExecutor(max_workers=40) as inner:
            batches=list(inner.map(lambda c:simulate(c,official,cache,False),cs[i::SHARDS]))
        write_jsonl(folder/'rows.jsonl',[r for b in batches for r in b],True)
        cache.db.close()
        print('completed part',i,flush=True)
    with ThreadPoolExecutor(max_workers=8) as outer:
        list(outer.map(run_part,range(SHARDS)))
    write_jsonl(P/'new_observations.jsonl',[r for i in range(SHARDS) for r in read_jsonl(shard(i)/'rows.jsonl')],True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['plan','generate','evaluate'])
    args=parser.parse_args()
    {'plan':plan,'generate':run,'evaluate':base.evaluate_expansion}[args.stage]()
