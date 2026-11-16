"""SQL joins and set-intersection audited, focal-user-disjoint paired study."""
import sys, math, sqlite3
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from activeb.common import digest,file_hash,read_json,read_jsonl,write_json,write_jsonl
from activeb.data import candidate_row,GENRES

VERSION='socialb-360-matched-blocks-v1'
SPLITS={'train':80,'validation':20,'test':20}

def prepare(project):
    output=project/'data'
    if (output/'manifest.json').exists():return verify(project)
    source=project.parent/'.togetherplay_work/baseline'
    sys.path.insert(0,str(source/'src'))
    from togetherplay.data import Dataset
    d=Dataset(source/'data');sys.path.pop(0)
    with np.load(source/'checkpoints/backbone/embeddings.npz') as archive:
        em={key:archive[key] for key in ['users','games']}
    ft=np.load(source/'data/train_features.npz')
    profiles=np.asarray(d.train@ft['content'])/np.maximum(np.asarray(d.train.sum(1)),1)
    if not np.allclose(profiles,ft['profile'],atol=1e-6):raise ValueError('Training-only profile lineage failed')
    single=d.games.tags.fillna('').str.lower().str.contains('singleplayer|single-player|single player',regex=True).to_numpy()
    multi=d.games.multiplayer_tag_proxy.astype(bool).to_numpy()
    eligible_games=set(map(int,np.flatnonzero(single&multi)))
    rng=np.random.default_rng(17)
    focal_pool=set(map(int,rng.permutation(d.n_users)[:400]))
    friends=defaultdict(set)
    for u,v in d.pairs:friends[int(u)].add(int(v));friends[int(v)].add(int(u))
    output.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(output/'qualification.sqlite3')
    db.executescript('DROP TABLE IF EXISTS ownership; DROP TABLE IF EXISTS friendship; DROP TABLE IF EXISTS games; DROP TABLE IF EXISTS focal_pool; CREATE TABLE ownership(user_id INTEGER,game_id INTEGER,PRIMARY KEY(user_id,game_id)); CREATE TABLE friendship(user_id INTEGER,friend_id INTEGER,PRIMARY KEY(user_id,friend_id)); CREATE TABLE games(game_id INTEGER PRIMARY KEY,eligible INTEGER); CREATE TABLE focal_pool(user_id INTEGER PRIMARY KEY);')
    db.executemany('INSERT OR IGNORE INTO ownership VALUES (?,?)',((int(u),int(g)) for u,g in zip(d.row,d.game)))
    db.executemany('INSERT INTO friendship VALUES (?,?)',((u,v) for u in friends for v in sorted(friends[u])))
    db.executemany('INSERT INTO games VALUES (?,?)',((g,int(g in eligible_games)) for g in range(d.n_games)))
    db.executemany('INSERT INTO focal_pool VALUES (?)',((u,) for u in sorted(focal_pool)));db.commit()
    sql='''SELECT a.game_id,f.friend_id FROM ownership a
      JOIN games g ON a.game_id=g.game_id AND g.eligible=1
      JOIN friendship f ON a.user_id=f.user_id
      JOIN ownership b ON b.user_id=f.friend_id AND b.game_id=a.game_id
      LEFT JOIN focal_pool p ON p.user_id=f.friend_id
      WHERE a.user_id=? AND a.game_id IN (?,?,?) AND p.user_id IS NULL ORDER BY a.game_id,f.friend_id'''
    available={};join_rows=0
    owned_sets={u:set(map(int,d.owned_games(u))) for u in range(d.n_users)}
    for u in sorted(focal_pool):
        rows=sorted((g,v) for v in friends[u]-focal_pool for g in eligible_games&owned_sets[u]&owned_sets[v])
        options=defaultdict(list)
        for g,v in rows:options[g].append(v)
        options={g:vs for g,vs in options.items() if len(vs)>=2}
        if len(options)>=3:available[u]=options
    if len(available)<sum(SPLITS.values()):raise ValueError('Insufficient real eligible focals')
    users=list(map(int,rng.permutation(sorted(available))[:sum(SPLITS.values())]))
    personas={}
    for u in range(d.n_users):
        # Independent per-user draws: no fixed cautious/easy or role/style mapping.
        pr=np.random.default_rng(np.random.SeedSequence([17,u]))
        personas[u]={'favorite_genres':[GENRES[i] for i in np.argsort(-profiles[u])[:2]],
          'play_style':str(pr.choice(['cautious','balanced','adventurous'])),
          'role_preference':str(pr.choice(['lead','support','flexible'])),
          'coordination_tolerance':float(pr.uniform(.02,.98)),
          'preferred_difficulty':str(pr.choice(['easy','normal'])),
          'social_preference':float(pr.uniform(.02,.98)),
          'synthetic_fields':['play_style','role_preference','coordination_tolerance','preferred_difficulty','social_preference']}
    contexts=[];blocks=[];offset=0
    for split,count in SPLITS.items():
        for number,u in enumerate(users[offset:offset+count]):
            ranked=sorted(available[u],key=lambda g:(-float(em['users'][u]@em['games'][g]),g))
            # Fixed interest-stratified selection, independent of simulator outcomes.
            gs=[ranked[int(rng.choice(chunk))] for chunk in np.array_split(np.arange(len(ranked)),3)]
            joined=db.execute(sql,(u,*gs)).fetchall();join_rows+=len(joined)
            expected={(g,v) for g in gs for v in available[u][g]}
            if set(joined)!=expected:raise ValueError('SQL JOIN differs from set intersection')
            for gi,g in enumerate(gs):
                vs=list(map(int,rng.choice(available[u][g],2,replace=False)))
                bid=f'{split}_u{u}_g{g}';mid=f'{split}_market_{number//2:03d}'
                record=d.games.iloc[g]
                game={k:str(record[k]) if isinstance(record[k],str) else '' for k in ['name','genres','tags','description']}
                game['source_game_id']=str(record.source_game_id)
                ids=[]
                for condition,v in [('solo',-1),('friend_a',vs[0]),('friend_b',vs[1])]:
                    cp={};ep={'g':em['games'][g].tolist()};tp={}
                    for role,player in [('u',u),('v',v if v>=0 else u)]:
                        p=dict(personas[player]);dot=float(em['users'][player]@em['games'][g])
                        p['interest']=1/(1+math.exp(-max(-40,min(40,dot))))
                        cp[role]=p;ep[role]=em['users'][player].tolist();tp[role]=profiles[player].tolist()
                    c={'version':VERSION,'split':split,'block_id':bid,'market_id':mid,'u':u,'v':v,'g':g,
                       'condition':condition,'action':'personal' if v<0 else 'linked','game':game,'personas':cp,
                       'embeddings':ep,'train_profile':tp,'seed':17,
                       'rules':{'ownership':{'u':True,'v':v>=0},'friendship':v>=0,'multiplayer_evidence':True,
                        'solo_allowed':True,'min_joint_players':2,'max_joint_players':2,'requires_complementary_roles':False,
                        'difficulties':['easy','normal'],'roles':['lead','support','flexible'],
                        'provenance':'Public Singleplayer + multiplayer tag proxy; easy/normal and role choices are fictional session preferences.'}}
                    c['legal_actions']=[c['action']];c['context_id']='ctx_'+digest(c)[:24]
                    contexts.append(c);ids.append(c['context_id'])
                blocks.append({'block_id':bid,'split':split,'u':u,'g':g,'friends':vs,'context_ids':ids,'market_id':mid})
        offset+=count
    db.close()
    used=sorted({c[r] for c in contexts for r in ['u','v'] if c[r]>=0})
    write_jsonl(output/'contexts.jsonl',contexts,True);write_json(output/'blocks.json',blocks,True)
    write_json(output/'personas.json',{str(u):personas[u] for u in used},True)
    audit={'version':VERSION,'seed':17,'source_users':int(d.n_users),'source_games':int(d.n_games),
      'source_friendships':len(d.pairs),'ownership_rows':len(d.game),'eligible_games':len(eligible_games),
      'set_screened_focal_pool':len(focal_pool),'sql_audited_focals':len(users),'join_result_rows':join_rows,'join_equals_set_intersection':True,
      'blocks':len(blocks),'contexts':len(contexts),'split_counts':dict(Counter(c['split'] for c in contexts)),
      'split_scope':'Disjoint focal users; all 400 focal candidates excluded from partners. Partners and games may overlap across splits.',
      'sql':sql,'selection':'Three interest rank strata per focal; two random eligible friends per game; seed17.',
      'source_hashes':{str(p):file_hash(p) for p in [source/'data/train_features.npz',source/'data/games.csv.gz',source/'data/dense_capped2000/interactions.npz',source/'data/dense_capped2000/friendships.csv.gz',source/'checkpoints/backbone/embeddings.npz']}}
    write_json(output/'metadata.json',audit,True)
    write_json(output/'manifest.json',{p.name:file_hash(p) for p in output.iterdir() if p.is_file()},True)
    return verify(project)

def verify(project):
    out=project/'data'
    for name,sha in read_json(out/'manifest.json').items():
        if file_hash(out/name)!=sha:raise ValueError('Data artifact changed: '+name)
    cs=read_jsonl(out/'contexts.jsonl');by=defaultdict(list)
    for c in cs:by[c['block_id']].append(c)
    if len({c['context_id'] for c in cs})!=len(cs):raise ValueError('Duplicate context')
    for rows in by.values():
        if len(rows)!=3 or {r['condition'] for r in rows}!={'solo','friend_a','friend_b'} or len({(r['u'],r['g'],r['split']) for r in rows})!=1:raise ValueError('Broken matched block')
        if len({digest(r['personas']['u']) for r in rows})!=1:raise ValueError('Focal persona differs across conditions')
    sets={s:{c['u'] for c in cs if c['split']==s} for s in SPLITS}
    if any(sets[a]&sets[b] for a,b in [('train','test'),('train','validation'),('validation','test')]):raise ValueError('Focal split leakage')
    if set.union(*sets.values())&{c['v'] for c in cs}:raise ValueError('Focal appears as partner')
    return read_json(out/'metadata.json')

def features(c):
    row=candidate_row(c,c['action']);row['condition']=c['condition']
    if c['condition']=='solo':row['Z_pre']['v']={k:0. for k in row['Z_pre']['v']}
    return row
