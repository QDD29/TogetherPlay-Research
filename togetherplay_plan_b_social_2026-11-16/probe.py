import sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent.parent/'.togetherplay_work/baseline'
sys.path.insert(0,str(root/'src'))
from togetherplay.data import Dataset
d=Dataset(root/'data')
single=d.games.tags.fillna('').str.lower().str.contains('singleplayer|single-player|single player',regex=True).to_numpy()
multi=d.games.multiplayer_tag_proxy.astype(bool).to_numpy()
games=set(np.flatnonzero(single&multi).tolist())
print({'users':d.n_users,'games':d.n_games,'friend_edges':len(d.pairs),'solo_and_multi_games':len(games)})
friends={u:set() for u in range(d.n_users)}
for u,v in d.pairs:friends[int(u)].add(int(v));friends[int(v)].add(int(u))
rng=np.random.default_rng(17)
focals=set(map(int,rng.permutation(d.n_users)[:400]))
eligible=[]
for u in sorted(focals):
 options={g:[v for v in sorted(friends[u]-focals) if d.owned[v,g]] for g in sorted(games&set(map(int,d.owned_games(u))))}
 options={g:vs for g,vs in options.items() if len(vs)>=2}
 if len(options)>=3:eligible.append((u,len(options)))
print({'eligible_focals':len(eligible),'first':eligible[:10]})
