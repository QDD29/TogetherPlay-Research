"""Read-only local progress; no credentials, API requests, or model inference."""
from pathlib import Path
import collections
import json
import sqlite3

ROOT=Path(__file__).resolve().parent

def snapshot():
    result={'project':ROOT.name,'reasoning_effort':'medium','seed':17,'runs':{}}
    cache=ROOT/'cache/openai/teacher.sqlite3'
    if cache.exists():
        with sqlite3.connect(f'{cache.as_uri()}?mode=ro',uri=True) as db:
            calls=[json.loads(p)['response'] for p, in db.execute("select payload from entries where kind='call' and status='complete'")]
            actions=[json.loads(p) for p, in db.execute("select payload from entries where kind='action' and status='complete'")]
            recoveries={k:json.loads(p) for k,p in db.execute("select key,payload from entries where kind='recovery' and status='complete'")}
            unresolved=[]
            for key,status in db.execute("select key,status from entries where kind='call' and status!='complete'"):
                replacement=recoveries.get(key,{}).get('replacement_call_key')
                recovered=db.execute("select status from entries where kind='call' and key=?",(replacement,)).fetchone() if replacement else None
                if status!='failed' or recovered!=('complete',):unresolved.append(key)
            result['api']={'completed_calls':len(calls),
                'input_tokens':sum(r['usage']['prompt_tokens'] for r in calls),
                'output_tokens':sum(r['usage']['completion_tokens'] for r in calls),
                'total_tokens':sum(r['usage']['total_tokens'] for r in calls),
                'finish_reasons':dict(collections.Counter(r['finish_reason'] for r in calls)),
                'server_models':sorted({r['server_model'] for r in calls}),
                'recovered_transport_failures':len(recoveries),
                'unresolved_call_keys':unresolved,
                'uncertain_failed_token_reservations':db.execute("select coalesce(sum(charged),0) from reservations where status='failed'").fetchone()[0],
                'first_behavior':dict(collections.Counter(d['decision'] for a in actions if a['status']=='valid' for d in a['first_decisions'].values())),
                'inflight_or_failed':db.execute("select status,count(*) from entries where kind='call' and status!='complete' group by status").fetchall()}
    for strategy in ('active_agent','active_score','random'):
        folder=ROOT/'runs'/f'openai_{strategy}'
        result['runs'][strategy]={'completed_contexts':len(list((folder/'labels/contexts').glob('*.json'))),
            'invalid_context_actions':len(list((folder/'labels/invalid').glob('*.json'))),
            'selection_rounds':len(list((folder/'acquisition').glob('round_*/selection.json'))),
            'completed_fits':len(list(folder.rglob('complete.json'))) if folder.exists() else 0,
            'dataset_frozen':(folder/'dataset/frozen_manifest.json').exists(),
            'results_ready':(folder/'results/summary.json').exists()}
    return result

if __name__=='__main__':
    print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
