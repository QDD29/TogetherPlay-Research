"""Independent structural verifier; never imports the construction code.
Full candidate membership and raw friendship provenance are checked.
Playtime raw-source reconciliation is a deterministic 1,000-pair sample, not a full rescan aggregation.
"""
from pathlib import Path
import argparse, ast, hashlib, json, time, zipfile
import numpy as np
import pandas as pd

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def encode(indices,size):
    x=np.zeros(size,dtype=np.uint8);x[indices]=1
    return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--archive',type=Path);p.add_argument('--report',type=Path);a=p.parse_args();root=a.root;t=time.perf_counter()
    summary=json.loads((root/'audit/dataset_summary.json').read_text());results=[]
    master=pd.read_csv(root/'data/dense_full/users.csv');master_uid=master.source_user_id.to_numpy();mn=len(master_uid)
    source_keys=None;sample_expected={};sample_found={}
    if a.archive:
        assert digest(a.archive)==summary['source_sha256']
        zz=np.load(root/'data/dense_full/interactions.npz',allow_pickle=False);ptr=zz['indptr'];gg=zz['game_index'];f=zz['playtime_forever'];r=zz['playtime_2weeks']
        sample_ix=np.random.default_rng(92013).choice(len(gg),1000,replace=False);gm=pd.read_csv(root/'data/game_mapping.csv').source_game_id.to_numpy();mult=int(gm.max()+1)
        for ix in sample_ix:
            user=master_uid[np.searchsorted(ptr,ix,side='right')-1];key=int(user)*mult+int(gm[gg[ix]])
            sample_expected[key]=(int(f[ix]),int(r[ix]))
        sample_keys=np.array(sorted(sample_expected),np.int64);source=[];direct=[]
        with zipfile.ZipFile(a.archive) as z:
            for name in sorted(z.namelist()):
                if name.endswith('/friends.csv'):
                    with z.open(name) as fp:
                        for c in pd.read_csv(fp,chunksize=300000,dtype=np.int64):
                            x=c.user1.to_numpy();y=c.user2.to_numpy();i=np.searchsorted(master_uid,x);j=np.searchsorted(master_uid,y)
                            ok=(i<mn)&(j<mn);ix=np.flatnonzero(ok);ok[ix]&=(master_uid[i[ix]]==x[ix])&(master_uid[j[ix]]==y[ix]);ok &= i!=j
                            i=i[ok];j=j[ok];source.append(np.minimum(i,j)*mn+np.maximum(i,j));direct.append(i*mn+j)
                elif name.endswith('/users_games.csv'):
                    with z.open(name) as fp:
                        for c in pd.read_csv(fp,chunksize=300000,dtype=np.int64):
                            keys=c.user_id.to_numpy()*mult+c.game_id.to_numpy();ok=np.isin(keys,sample_keys)
                            for key,fv,rv in zip(keys[ok],c.playtime_forever.to_numpy()[ok],c.playtime_2weeks.to_numpy()[ok]):
                                old=sample_found.get(int(key),(0,0));sample_found[int(key)]=(max(old[0],int(fv)),max(old[1],int(rv)))
        source_keys=np.unique(np.concatenate(source));directions=np.unique(np.concatenate(direct));assert sample_found==sample_expected
        print('Raw-source reconciliation complete',flush=True)
    games=pd.read_csv(root/'data/games.csv.gz',keep_default_na=False);M=len(games)
    mp=np.flatnonzero(games.tags.map(lambda x:bool(set(ast.literal_eval(x))&{'Multiplayer','Co-op','Online Co-Op','Online PvP'})).to_numpy());mpmask=encode(mp,M)
    for view in summary['views']:
        name=view['view'];path=root/'data'/name;users=pd.read_csv(path/'users.csv');friends=pd.read_csv(path/'friendships.csv.gz');n=len(users)
        assert users.user_index.tolist()==list(range(n));assert users.source_user_id.is_unique
        with np.load(path/'interactions.npz',allow_pickle=False) as z:
            ptr=z['indptr'];gi=z['game_index'];f=z['playtime_forever'];r=z['playtime_2weeks'];sp=z['positive_split'];rv=z['recent_playtime_valid']
        assert len(ptr)==n+1 and ptr[0]==0 and ptr[-1]==len(gi)
        assert np.array_equal(rv,r<=f);assert np.array_equal(sp==0,f==0);assert np.isin(sp,[0,1,2,3]).all()
        bits=[]
        for i in range(n):
            idx=gi[ptr[i]:ptr[i+1]];assert np.all(np.diff(idx)>0);assert idx.min()>=0 and idx.max()<M
            assert len(idx)==users.iloc[i].owned_games
            labels=sp[ptr[i]:ptr[i+1]];assert all(np.any(labels==s) for s in (1,2,3))
            bits.append(encode(idx,M)&mpmask)
        with np.load(path/'pair_games.npz',allow_pickle=False) as q:ep=q['indptr'];eg=q['game_index']
        u=friends.user_u.to_numpy();v=friends.user_v.to_numpy();assert (u<v).all();assert len(np.unique(u*n+v))==len(u)
        assert not friends.is_synthetic.any()
        assert np.array_equal(np.diff(ep),friends.shared_multiplayer_tag_games.to_numpy())
        assert np.diff(ep).min()>=5
        for i,(x,y) in enumerate(zip(u,v)):
            ix=eg[ep[i]:ep[i+1]];assert np.all(np.diff(ix)>0)
            assert encode(ix,M)==(bits[x]&bits[y]),(name,i,'candidate mismatch')
        degrees=np.bincount(np.r_[u,v],minlength=n);assert degrees.min()>=10
        assert np.array_equal(degrees,users.eligible_friend_degree.to_numpy())
        d=[]
        for part,minimum,column in [('train',4,'train_friend_degree'),('validation',2,'validation_friend_degree'),('test',2,'test_friend_degree')]:
            pick=friends.pair_split==part;dd=np.bincount(np.r_[u[pick],v[pick]],minlength=n);assert dd.min()>=minimum;assert np.array_equal(dd,users[column].to_numpy());d.append(int(dd.min()))
        if source_keys is not None:
            sm=users.master_user_index.to_numpy();kk=np.minimum(sm[u],sm[v])*mn+np.maximum(sm[u],sm[v]);assert np.isin(kk,source_keys).all()
            both=np.isin(sm[u]*mn+sm[v],directions)&np.isin(sm[v]*mn+sm[u],directions)
            assert np.array_equal(both,friends.observed_both_directions.to_numpy())
        adj=[set() for _ in range(n)];ta=[set() for _ in range(n)]
        for x,y,part in zip(u,v,friends.pair_split):
            adj[x].add(int(y));adj[y].add(int(x))
            if part=='test':ta[x].add(int(y));ta[y].add(int(x))
        markets=pd.read_csv(path/'constructed_markets.csv.gz');market_checks=0
        for mid,g in markets.groupby('market_id',sort=False):
            assert g.user_index.is_unique;assert int(g.is_focal_user.sum())==1
            members=set(g.user_index);active=ta if mid.startswith('neighborhood_test') else adj
            dd=[len(active[x]&members) for x in g.user_index];assert dd==g.eligible_partners_in_roster.tolist();market_checks+=len(g)
        results.append({'view':name,'users_checked':n,'friend_edges_checked':len(u),'candidate_triplets_checked':len(eg),'raw_friend_lineage_checked':source_keys is not None,'minimum_split_degrees':d,'market_user_opportunities_checked':market_checks,'recent_time_anomalies_marked':int((~rv).sum())})
        print('Verified',name,flush=True)
    out={'status':'PASS','scope':'structural dataset checks, complete candidate-set equality, all roster induced degrees; raw friendship lineage when archive supplied','views':results,'raw_source_sha256_checked':bool(a.archive),'raw_playtime_sample_pairs_checked':len(sample_found),'raw_playtime_check_is_sample_only':True,'no_model_effectiveness_test':True,'elapsed_seconds':time.perf_counter()-t}
    (a.report or (root/'audit/verification.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
