"""Real qualification, training-only interest, explicitly hypothetical personas."""
from __future__ import annotations
import importlib
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from .common import SEED, digest, file_hash, read_json, read_jsonl, write_json, write_jsonl
from .environment import ACTIONS, legal_actions

GENRES = ('Action', 'Strategy', 'RPG', 'Simulation', 'Sports', 'Casual')
DATA_VERSION = 'activeb-pair-block-v1'
FORBIDDEN = {'slot', 'slots', 'availability', 'available', 'occupied_slots', 'fatigue', 'trust', 'pre_memory'}

def game_features(game):
    tags = game['tags'].lower()
    result = {f'genre_{g}': float(g in game['genres']) for g in GENRES}
    for key, words in {'coop': ('co-op','co op'), 'competitive': ('pvp','competitive'),
                       'difficult': ('difficult','tactical'), 'casual': ('relaxing','casual'),
                       'singleplayer': ('singleplayer',)}.items():
        result['tag_' + key] = float(any(w in tags for w in words))
    return result

def candidate_row(context, action):
    if action not in context['legal_actions']:
        raise ValueError('Illegal candidate action')
    x = game_features(context['game'])
    x.update({f'game_embedding_{i:02d}': float(v) for i,v in enumerate(context['embeddings']['g'])})
    x.update({f'action_{name}': float(action == name) for name in ACTIONS})
    x['solo_allowed'] = float(context['rules']['solo_allowed'])
    x['requires_complementary_roles'] = float(context['rules']['requires_complementary_roles'])
    z = {}
    for role in ('u','v'):
        p = context['personas'][role]
        r = {key: float(p[key]) for key in ('interest','coordination_tolerance','social_preference')}
        r['prefers_easy'] = float(p['preferred_difficulty'] == 'easy')
        r.update({f'role_{name}': float(p['role_preference'] == name) for name in ('lead','support','flexible')})
        r.update({f'style_{name}': float(p['play_style'] == name) for name in ('cautious','balanced','adventurous')})
        r.update({f'genre_{name}': float(context['train_profile'][role][i]) for i,name in enumerate(GENRES)})
        r.update({f'person_embedding_{i:02d}': float(v) for i,v in enumerate(context['embeddings'][role])})
        z[role] = r
    return {key: context[key] for key in ('context_id','block_id','market_id','split','u','v','g')} | {
        'action': action, 'X_pre': x, 'Z_pre': z}

def build_pool(project, config):
    project = Path(project)
    output = project / 'data'
    signature = digest({'data_config': config, 'version': DATA_VERSION, 'seed': SEED})
    if (output / 'metadata.json').exists():
        meta = read_json(output / 'metadata.json')
        if meta['config_hash'] != signature:
            raise ValueError('Frozen pool differs from config: use a new project/version')
        verify_pool(project)
        return meta
    source = project.parent / '.togetherplay_work' / 'baseline'
    legacy_meta = read_json(project.parent / 'togetherplay_plan_b_2026-11-15/data/metadata.json')
    legacy_personas = read_json(project.parent / 'togetherplay_plan_b_2026-11-15/data/personas.json')
    sys.path.insert(0, str(source / 'src'))
    try:
        Dataset = importlib.import_module('togetherplay.data').Dataset
        d = Dataset(source / 'data')
    finally:
        sys.path.pop(0)
    embeddings = np.load(source / 'checkpoints/backbone/embeddings.npz')
    frozen = np.load(source / 'data/train_features.npz')
    profiles = np.asarray(d.train @ frozen['content']) / np.maximum(np.asarray(d.train.sum(axis=1)),1)
    if not np.allclose(profiles, frozen['profile'], atol=1e-6):
        raise ValueError('Profile lineage not training only')
    users = sorted(legacy_meta['users'])
    games = sorted(legacy_meta['games'])
    rng = np.random.default_rng(SEED)
    social = np.linspace(0.02,0.98,len(users))
    rng.shuffle(social)
    personas = {}
    for user, social_value in zip(users,social):
        old = legacy_personas[str(user)]
        p = {k:old[k] for k in ('favorite_genres','play_style','role_preference','coordination_tolerance','preferred_difficulty')}
        p['social_preference'] = float(social_value)
        p['synthetic_fields'] = ['play_style','role_preference','coordination_tolerance','preferred_difficulty','social_preference']
        personas[user] = p
    user_set, game_set = set(users), set(games)
    by_split = {s:[] for s in ('train','validation','test')}
    for idx,(u,v) in enumerate(d.pairs):
        if int(u) not in user_set or int(v) not in user_set:
            continue
        options = sorted(game_set & set(map(int,d.shared_games(idx))))
        options = [g for g in options if bool(d.games.iloc[g].multiplayer_tag_proxy)]
        if len(options) >= 2 and str(d.pair_split[idx]) in by_split:
            by_split[str(d.pair_split[idx])].append((idx,int(u),int(v),options))
    contexts, blocks = [], []
    availability = {s:len(rows) for s,rows in by_split.items()}
    for split in by_split:
        pool = by_split[split]
        target = int(config['blocks'][split])
        if len(pool) < target:
            raise ValueError(f'Only {len(pool)} eligible 2-game pairs in {split}; need {target}')
        indices = rng.permutation(len(pool))[:target]
        for number,index in enumerate(indices):
            pi,u,v,options = pool[int(index)]
            # Pick two genuinely owned games; emphasize different observed tag vectors.
            first = options[number % len(options)]
            ff = game_features({'tags':str(d.games.iloc[first].tags),'genres':str(d.games.iloc[first].genres)})
            second = max((g for g in options if g != first), key=lambda g:(sum(abs(ff[k]-game_features({'tags':str(d.games.iloc[g].tags),'genres':str(d.games.iloc[g].genres)})[k]) for k in ff), -g))
            block_id = f'{split}_pair_{pi}'
            market_id = f'{split}_market_{number // 2:03d}'
            cids = []
            for g in (first, second):
                record = d.games.iloc[g]
                game = {'name':str(record['name']), 'genres':str(record.genres), 'tags':str(record.tags),
                        'description':str(record.description) if isinstance(record.description,str) else '',
                        'source_game_id':str(record.source_game_id), 'evidence':[]}
                game['evidence'] = [{'id':'game.tags','text':game['tags']}, {'id':'game.genres','text':game['genres']},
                                    {'id':'game.description','text':game['description']}]
                cp = {}
                for role,user in (('u',u),('v',v)):
                    p = dict(personas[user])
                    dot = float(np.dot(embeddings['users'][user],embeddings['games'][g]))
                    p['interest'] = 1/(1+math.exp(-max(-40,min(40,dot))))
                    cp[role] = p
                c = {'version':DATA_VERSION,'split':split,'block_id':block_id,'market_id':market_id,
                     'source_pair_index':pi,'u':u,'v':v,'g':g,'game':game,'personas':cp,
                     'rules':{'ownership':{'u':True,'v':True},'friendship':True,'multiplayer_evidence':True,
                              'solo_allowed':True,'min_joint_players':2,'max_joint_players':2,
                              'requires_complementary_roles':False,'difficulties':['easy','normal'],
                              'roles':['lead','support','flexible'],
                              'provenance':'Hypothetical two-person session; no time constraints or invented role requirements.'},
                     'train_profile':{'u':profiles[u].tolist(),'v':profiles[v].tolist()},
                     'embeddings':{'u':embeddings['users'][u].tolist(),'v':embeddings['users'][v].tolist(),'g':embeddings['games'][g].tolist()},
                     'seed':SEED}
                if not d.owned[u,g] or not d.owned[v,g]:
                    raise ValueError('Ownership violation')
                c['context_id'] = 'ctx_' + digest(c)[:24]
                c['legal_actions'] = legal_actions(c)
                contexts.append(c)
                cids.append(c['context_id'])
            blocks.append({'block_id':block_id,'split':split,'context_ids':cids,'u':u,'v':v,
                           'games':[first,second], 'design':'same real pair, two games; fixed hypothetical persona'})
    markets = []
    for mid in sorted({c['market_id'] for c in contexts}):
        cs = [c for c in contexts if c['market_id']==mid]
        roster = sorted({c[r] for c in cs for r in ('u','v')})
        markets.append({'market_id':mid,'split':cs[0]['split'],'context_ids':[c['context_id'] for c in cs],
                        'budget':max(2,len(roster)//2),'roster':roster,
                        'legal_actions_by_context':{c['context_id']:c['legal_actions'] for c in cs}})
    audit = audit_pool(contexts,blocks,markets)
    source_paths = [source/'data/dense_capped2000/interactions.npz',source/'data/dense_capped2000/friendships.csv.gz',
                    source/'data/dense_capped2000/pair_games.npz',source/'data/games.csv.gz',
                    source/'data/train_features.npz',source/'checkpoints/backbone/embeddings.npz']
    meta = {'version':DATA_VERSION,'seed':SEED,'config_hash':signature,'config':config,**audit,
            'eligible_blocks_available':availability,'source_hashes':{str(p):file_hash(p) for p in source_paths},
            'interpretation':'Real qualification and training-only interest; hypothetical personas and synthetic utility, not real co-play.',
            'removed':['time','availability','fatigue','trust','random pair memories','random complementary role rule'],
            'split_scope':'Held-out real friend pairs; users/games can overlap; not cold-user/cold-game.',
            'interest_lineage':'Frozen LightGCN trained on positive_split=1; public ownership may include test membership but no test playtime.',
            'features':list(candidate_row(contexts[0],'none')['X_pre']),
            'condition_features':list(candidate_row(contexts[0],'none')['Z_pre']['u'])}
    write_jsonl(output/'contexts.jsonl',contexts,True)
    write_json(output/'blocks.json',blocks,True)
    write_json(output/'markets.json',markets,True)
    write_json(output/'metadata.json',meta,True)
    write_json(output/'manifest.json',{p.name:file_hash(p) for p in output.iterdir() if p.name in ('contexts.jsonl','blocks.json','markets.json','metadata.json')},True)
    return meta

def audit_pool(contexts,blocks,markets):
    cids = {c['context_id'] for c in contexts}
    if len(cids)!=len(contexts):
        raise ValueError('Duplicate context')
    split_pairs = {s:{tuple(sorted((c['u'],c['v']))) for c in contexts if c['split']==s} for s in ('train','validation','test')}
    if any(split_pairs[a]&split_pairs[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Pair split leakage')
    for c in contexts:
        if any(key in c['rules'] or any(key in c['personas'][r] for r in ('u','v')) for key in FORBIDDEN):
            raise ValueError('Removed context field reintroduced')
        if legal_actions(c)!=c['legal_actions']:
            raise ValueError('Incomplete actions')
        row = candidate_row(c,'none')
        if any(not math.isfinite(v) for f in (row['X_pre'],*row['Z_pre'].values()) for v in f.values()):
            raise ValueError('Nonfinite feature')
    for b in blocks:
        cs=[c for c in contexts if c['context_id'] in b['context_ids']]
        if len(cs)!=2 or {c['split'] for c in cs}!={b['split']} or len({(c['u'],c['v']) for c in cs})!=1:
            raise ValueError('Invalid controlled block')
        if any(c['block_id']!=b['block_id'] or (c['u'],c['v'])!=(b['u'],b['v']) for c in cs) or sorted(c['g'] for c in cs)!=sorted(b['games']):
            raise ValueError('Block metadata mismatch')
        for r in ('u','v'):
            if {k:v for k,v in cs[0]['personas'][r].items() if k!='interest'} != {k:v for k,v in cs[1]['personas'][r].items() if k!='interest'}:
                raise ValueError('Persona changes within game contrast')
    if Counter(cid for b in blocks for cid in b['context_ids'])!=Counter(cids):
        raise ValueError('Block coverage')
    if Counter(cid for m in markets for cid in m['context_ids'])!=Counter(cids):
        raise ValueError('Market coverage')
    for m in markets:
        cs=[c for c in contexts if c['context_id'] in m['context_ids']]
        if any(c['split']!=m['split'] or c['market_id']!=m['market_id'] for c in cs):
            raise ValueError('Market mixes split or context membership')
        if sorted({c[r] for c in cs for r in ('u','v')})!=m['roster']:
            raise ValueError('Market roster mismatch')
        people={}
        for c in cs:
            for role in ('u','v'):
                p={k:v for k,v in c['personas'][role].items() if k!='interest'}
                if c[role] in people and people[c[role]]!=p:
                    raise ValueError('Market persona inconsistency')
                people[c[role]]=p
    return {'contexts':len(contexts),'blocks':len(blocks),'markets':len(markets),
            'split_counts':dict(Counter(c['split'] for c in contexts)), 'passed':True}

def verify_pool(project):
    root=Path(project)/'data'
    for name,sha in read_json(root/'manifest.json').items():
        if file_hash(root/name)!=sha:
            raise ValueError(f'Frozen pool corrupted: {name}')
    return audit_pool(read_jsonl(root/'contexts.jsonl'),read_json(root/'blocks.json'),read_json(root/'markets.json'))

def load_pool(project):
    verify_pool(project)
    root=Path(project)/'data'
    return read_jsonl(root/'contexts.jsonl'),read_json(root/'blocks.json'),read_json(root/'markets.json')
