"""Minimal loader. Anonymous IDs are scoped to this dataset, not previous experiments."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

class DenseFriendsDataset:
    def __init__(self, root: str | Path, view: str = 'dense_capped2000'):
        self.root=Path(root); self.view=view; path=self.root/'data'/view
        self.users=pd.read_csv(path/'users.csv')
        self.friends=pd.read_csv(path/'friendships.csv.gz')
        self.games=pd.read_csv(self.root/'data/game_mapping.csv')
        self.interactions=np.load(path/'interactions.npz',allow_pickle=False)
        self.pair_games=np.load(path/'pair_games.npz',allow_pickle=False)
        self.ptr=self.interactions['indptr'];self.games_idx=self.interactions['game_index']
        self.pair_ptr=self.pair_games['indptr'];self.pair_idx=self.pair_games['game_index']
        self.shape=tuple(self.interactions['shape'])
    def friends_of(self,user_index:int,pair_split:str|None=None)->pd.DataFrame:
        if not 0<=user_index<len(self.users): raise IndexError('user_index outside selected view')
        f=self.friends
        mask=(f.user_u==user_index)|(f.user_v==user_index)
        if pair_split is not None:
            if pair_split not in {'train','validation','test'}:raise ValueError('Invalid pair split')
            mask &= f.pair_split==pair_split
        return f.loc[mask].copy()
    def common_games(self,edge_index:int)->np.ndarray:
        if not 0<=edge_index<len(self.friends): raise IndexError('edge_index outside selected view')
        return self.pair_idx[self.pair_ptr[edge_index]:self.pair_ptr[edge_index+1]].copy()
    def owned_games(self,user_index:int)->np.ndarray:
        if not 0<=user_index<len(self.users): raise IndexError('Invalid user index')
        return self.games_idx[self.ptr[user_index]:self.ptr[user_index+1]].copy()
    def training_graph(self)->sparse.csr_matrix:
        # Withheld positive records remain known ownership candidates, but are not training edges.
        label=self.interactions['positive_split'];rows=np.repeat(np.arange(self.shape[0]),np.diff(self.ptr));keep=label==1
        return sparse.csr_matrix((np.ones(int(keep.sum()),np.float32),(rows[keep],self.games_idx[keep])),shape=self.shape)
    def recent_playtime(self)->np.ndarray:
        x=self.interactions['playtime_2weeks'].astype(np.float64)
        valid=self.interactions['recent_playtime_valid']
        x[~valid]=np.nan  # Preserve original values in the archive; expose anomalies as missing here.
        return x

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--view',default='dense_capped2000');p.add_argument('--user',type=int,default=0);a=p.parse_args()
    ds=DenseFriendsDataset(a.root,a.view);f=ds.friends_of(a.user)
    print(json.dumps({'view':a.view,'user_index':a.user,'source_user_id':int(ds.users.iloc[a.user].source_user_id),'eligible_friends':len(f),'test_friends':len(ds.friends_of(a.user,'test')),'first_three_pairs':[{'edge_index':int(r.edge_index),'partner_user_index':int(r.user_v if r.user_u==a.user else r.user_u),'common_game_appids':ds.games.iloc[ds.common_games(int(r.edge_index))[:8]].source_game_id.tolist()} for r in f.head(3).itertuples()]},ensure_ascii=False,indent=2))
