from __future__ import annotations
import ast, shutil
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from .common import ROOT, dump_json, sha256

GENRES=['Action','Strategy','RPG','Simulation','Sports','Casual']

def prepare_data(source):
    source=Path(source); out=ROOT/'data'/'dense_capped2000';out.mkdir(parents=True,exist_ok=True)
    for name in ['interactions.npz','pair_games.npz','users.csv','friendships.csv.gz','audit.json']:
        shutil.copy2(source/'data'/'dense_capped2000'/name,out/name)
    for name in ['games.csv.gz','game_mapping.csv']:
        shutil.copy2(source/'data'/name,ROOT/'data'/name)
    source_files={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/'data').rglob('*')) if p.is_file()}
    dump_json(ROOT/'audit'/'active_data_manifest.json',source_files)
    d=Dataset();train=(d.split==1)
    user_stats=np.zeros((d.n_users,6),np.float32)
    cnt=np.bincount(d.row[train],minlength=d.n_users)
    sums=np.bincount(d.row[train],weights=np.log1p(d.minutes[train]),minlength=d.n_users)
    user_stats[:,0]=np.log1p(cnt)/8
    user_stats[:,1]=sums/np.maximum(cnt,1)/10
    user_stats[:,2]=np.log1p(np.diff(d.indptr))/8 # known library membership, no test playtime
    train_csr=sparse.csr_matrix((np.ones(train.sum(),np.float32),(d.row[train],d.game[train])),shape=d.shape)
    tags=d.games.tags.fillna('').str.lower()
    gs=np.zeros((d.n_games,10),np.float32)
    gs[:,0]=d.games.multiplayer_tag_proxy.astype(bool)
    gs[:,1]=tags.str.contains('co-op|co op',regex=True)
    gs[:,2]=tags.str.contains('pvp|competitive',regex=True)
    gs[:,3]=tags.str.contains('singleplayer')
    gs[:,4]=np.log1p(np.maximum(pd.to_numeric(d.games.numReviews,errors='coerce').fillna(0),0))/15
    gs[:,5]=pd.to_numeric(d.games.avgReviewScore,errors='coerce').fillna(50).to_numpy()/100
    gs[:,6]=np.log1p(np.maximum(pd.to_numeric(d.games.price,errors='coerce').fillna(0),0))/5
    gs[:,7]=np.log1p(np.asarray(train_csr.sum(0)).ravel())/9
    gs[:,8]=tags.str.contains('difficult|tactical|strategy')
    gs[:,9]=tags.str.contains('relaxing|casual')
    content=np.stack([d.games.genres.fillna('').str.contains(g,regex=False).to_numpy() for g in GENRES],axis=1).astype(np.float32)
    content[content.sum(1)==0,-1]=1
    content/=np.maximum(content.sum(1,keepdims=True),1)
    profile=np.asarray(train_csr@content)/np.maximum(cnt[:,None],1)
    user_stats[:,3]=np.asarray(train_csr@gs[:,1]).ravel()/np.maximum(cnt,1)
    user_stats[:,4]=np.asarray(train_csr@gs[:,2]).ravel()/np.maximum(cnt,1)
    user_stats[:,5]=np.asarray(train_csr@gs[:,8]).ravel()/np.maximum(cnt,1)
    np.savez_compressed(ROOT/'data'/'train_features.npz',user_stats=user_stats,game_stats=gs,content=content,profile=profile.astype(np.float32))
    dump_json(ROOT/'audit'/'feature_lineage.json',dict(user_stats='positive_split=1 only, except known ownership count',
        profile='mean of public genre vectors over positive_split=1', game_popularity='positive_split=1 only',
        public_metadata='game catalog: tags/reviews/price', excluded=['positive_games_audit_only','test playtime','hidden simulator traits','outcomes']))

class Dataset:
    def __init__(self, root=None):
        self.root=Path(root or ROOT/'data'); p=self.root/'dense_capped2000'
        z=np.load(p/'interactions.npz');self.shape=tuple(z['shape']);self.n_users,self.n_games=self.shape
        self.indptr=z['indptr'];self.game=z['game_index'];self.minutes=z['playtime_forever'];self.split=z['positive_split']
        self.row=np.repeat(np.arange(self.n_users,dtype=np.int32),np.diff(self.indptr))
        self.owned=sparse.csr_matrix((np.ones(len(self.game),np.float32),self.game,self.indptr),shape=self.shape)
        m=self.split==1
        self.train=sparse.csr_matrix((np.ones(m.sum(),np.float32),(self.row[m],self.game[m])),shape=self.shape)
        self.friends=pd.read_csv(p/'friendships.csv.gz')
        q=np.load(p/'pair_games.npz');self.pair_ptr=q['indptr'];self.pair_game=q['game_index']
        self.users=pd.read_csv(p/'users.csv');self.games=pd.read_csv(self.root/'games.csv.gz')
        self.pairs=self.friends[['user_u','user_v']].to_numpy(np.int32)
        self.pair_split=self.friends.pair_split.to_numpy()
    def owned_games(self,u):return self.game[self.indptr[u]:self.indptr[u+1]]
    def shared_games(self,p):return self.pair_game[self.pair_ptr[p]:self.pair_ptr[p+1]]
