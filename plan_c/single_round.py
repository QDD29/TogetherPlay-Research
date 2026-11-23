"""Offline proposal and one independent reply per contacted player."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import sqlite3
import threading
import time

from activeb.common import digest, read_json, read_jsonl, write_jsonl
from activeb.providers import OpenAICompatibleProvider, ProviderError

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs/single_round'
MODES = {'cooperative': {9, 38, 39, 48}, 'competitive': {36, 37, 47, 49}}
PLAYBOOK = {
    'Terraria': [('dig and explore','explore','explore'),('build a structure','build','build'),
                 ('fight enemies','combat','fight')],
    'A Hat in Time': [('explore a world','explore','explore giant worlds'),
                      ('recover Time Pieces','collect','recover time pieces')],
    'Stardew Valley': [('work on the farm plot','build','farm plot')],
    'Left 4 Dead': [('survive the zombie hordes together','combat','swarming zombie hordes')],
    'Left 4 Dead 2': [('play a cooperative campaign','combat','five expansive campaigns')],
}
PLAY_TYPES = {title:kind for entries in PLAYBOOK.values() for title,kind,_ in entries}


def cohort():
    ids = {row['context_id'] for split in ('train', 'validation', 'test')
           for row in read_jsonl(ROOT / f'runs/openai_verified/datasets/{split}.jsonl')}
    return [c for c in read_jsonl(ROOT / 'data/contexts.jsonl') if c['context_id'] in ids]


def catalog(c, official):
    categories = {row['id'] for row in official[str(c['g'])]['categories']}
    game=c['game']
    solo=c['v']<0
    entries=PLAYBOOK.get(game['name'],[])
    detailed=[name for name,_,source in entries if source in game['description'].lower()
              and (not solo or not game['name'].startswith('Left 4 Dead'))]
    if solo:
        return detailed or ['single-player session']
    modes=[name for name,evidence in MODES.items() if evidence & categories]
    if detailed and 'cooperative' in modes:
        modes.remove('cooperative')
        modes.extend(detailed)
    return modes or ['multiplayer session']


def schema(fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


class Cache:
    def __init__(self, folder, budget=None, cache_only=False):
        self.cache_only=cache_only
        self.budget=budget or {}
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.ledger_lock = threading.Lock()
        self.db = sqlite3.connect(folder/'calls.sqlite', check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, status TEXT, answer TEXT)')
        from activeb.teacher import FrozenCache
        self.ledger = FrozenCache(folder/'budget.sqlite')
        self.db.commit()

    @staticmethod
    def request(role, payload, fields, fixture):
        effort = 'high' if role == 'coordinator' else 'medium'
        instruction = ('Choose one listed play mode using the public interest evidence. Return its exact name.'
                       if role == 'coordinator' else
                       'Independently accept or decline this exact invitation as the supplied simulated player. '
                       'Rate anticipated satisfaction in [0,1]. Use only this player profile. No negotiation.')
        messages = [dict(role='system', content=instruction),
                    dict(role='user', content=json.dumps(payload, ensure_ascii=False))]
        key = digest([role, effort, 'gpt-6-luna', messages, fields, fixture])
        return key,effort,messages

    def call(self, role, payload, fields, fixture):
        key,effort,messages=self.request(role,payload,fields,fixture)
        with self.lock:
            row = self.db.execute('SELECT status,answer FROM calls WHERE id=?', (key,)).fetchone()
            if row:
                if row[0] == 'done':
                    return json.loads(row[1])['value']
                if row[0]!='error' or json.loads(row[1]) not in (
                        'Provider transport failure; no automatic retry','database is locked'):
                    raise RuntimeError(f'Unresolved request {key}; inspect reservation before retry')
            if self.cache_only:
                raise RuntimeError('Offline replay encountered a missing response')
            self.db.execute('INSERT OR REPLACE INTO calls VALUES(?,?,?)', (key,'reserved',None))
            self.db.commit()
        try:
            if fixture:
                number = int(key[:8], 16)
                value = ({'mode': payload['options'][number % len(payload['options'])]} if role == 'coordinator'
                         else {'accept': number % 5 != 0, 'satisfaction': (number % 101)/100})
                log = {'fixture': True}
            else:
                config = {**read_json(ROOT/'configs/openai.json'), **self.budget}
                config.update(reasoning_effort=effort,
                              allow_cloud=True, allow_generate=True, cache_only=False)
                # A transport failure may still be billed. Keep its reservation
                # and charge each retry as a new attempt within the same budget.
                with self.ledger.connect() as db:
                    previous=db.execute('SELECT COUNT(*) FROM reservations WHERE key=? OR key LIKE ?',
                                        (key,key+':%')).fetchone()[0]
                for attempt in range(previous,5):
                    attempt_key=key if not attempt else f'{key}:{attempt}'
                    with self.ledger_lock:
                        self.ledger.claim(attempt_key,config['max_input_tokens']+config['max_output_tokens'],
                                          config['max_calls'],config['max_total_tokens'])
                    try:
                        log=OpenAICompatibleProvider(config).complete(messages,schema(fields))
                    except ProviderError as exc:
                        with self.ledger_lock:
                            self.ledger.put('call',attempt_key,{'error':str(exc)},status='failed')
                        if (exc.status_code not in (429,500,502,503,504) and
                            'transport failure' not in str(exc)) or attempt==4:
                            raise
                        time.sleep(2**attempt)
                        continue
                    with self.ledger_lock:
                        self.ledger.put('call',attempt_key,log,charged=log['usage']['total_tokens'])
                    break
                else:
                    raise RuntimeError('Per-request attempt budget exhausted')
                if log['finish_reason'] != 'stop':
                    raise ValueError(log['finish_reason'])
                value = json.loads(log['raw'])
            if role == 'coordinator':
                if value['mode'] not in payload['options']:
                    raise ValueError('Unverified proposal')
            elif type(value['accept']) is not bool or not 0 <= value['satisfaction'] <= 1:
                raise ValueError('Invalid response')
        except Exception as exc:
            with self.lock:
                self.db.execute('UPDATE calls SET status=?,answer=? WHERE id=?',
                                ('error',json.dumps(str(exc)),key))
                self.db.commit()
            raise
        with self.lock:
            self.db.execute('UPDATE calls SET status=?,answer=? WHERE id=?',
                            ('done', json.dumps(dict(value=value,model_log=log,effort=effort,
                                                    role=role,request=payload)),key))
            self.db.commit()
        return value


def simulate(c, official, cache, fixture):
    options = catalog(c, official)
    joint = c['v'] >= 0
    roles = ['u','v'] if joint else ['u']
    public = {r: {k:c['personas'][r][k] for k in ('interest','favorite_genres')} for r in roles}
    scenario = dict(game=c['game']['name'], genres=c['game']['genres'], options=options,
                    public_interests=public, arrangement='with friend' if joint else 'alone')
    # Opaque trial ID separates independent contexts with otherwise identical public evidence.
    scenario['trial'] = digest(c['context_id'])[:12]
    proposed = cache.call('coordinator', scenario, {'mode':dict(type='string',enum=options)}, fixture)['mode']
    rows = []
    repeats = 2 if c['split']=='test' else 1
    for mode in [proposed] + [m for m in options if m != proposed]:
        for repeat in range(repeats):
            answers = {}
            for r in roles:
                payload = dict(game=scenario['game'], genres=scenario['genres'], arrangement=scenario['arrangement'],
                               mode=mode, public_interests=public, self_role=r, persona=c['personas'][r],
                               trial=scenario['trial'], repeat=repeat)
                answers[r] = cache.call('player', payload, {'accept':dict(type='boolean'),
                    'satisfaction':dict(type='number',minimum=0,maximum=1)}, fixture)
            joined = all(a['accept'] for a in answers.values())
            sat = answers['u']['satisfaction']
            rows.append(dict(context_id=c['context_id'],block_id=c['block_id'],split=c['split'], mode=mode,
                             source='natural' if mode==proposed else 'controlled', repeat=repeat,
                             answers=answers, joined=int(joined), satisfaction=sat, experience=joined*sat,
                             net=joined*(sat-.35)-(.031 if joint else .025)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--fixture',action='store_true')
    args = parser.parse_args()
    contexts = cohort()
    folder = OUT/('fixture' if args.fixture else 'openai')
    cache = Cache(folder)
    official = read_json(ROOT/'audits/official_mode_checks.json')
    chosen=contexts[:args.limit or None]
    batches={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(simulate,c,official,cache,args.fixture):c['context_id'] for c in chosen}
        try:
            for future in as_completed(futures):
                batches[futures[future]]=future.result()
        finally:
            for future in futures:
                future.cancel()
    rows=[row for c in chosen for row in batches[c['context_id']]]
    write_jsonl(folder/(f'pilot-{args.limit}.jsonl' if args.limit else 'observations.jsonl'),rows)
    print(f'{len(rows)} observations; fixture={args.fixture}')


if __name__ == '__main__':
    main()
