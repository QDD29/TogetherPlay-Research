"""Build source-traceable dense views. All friendship/ownership entries are real source records.
Only splits and market rosters are constructed. No success or satisfaction outcomes are generated.
"""
from __future__ import annotations
import argparse,json,time,resource,zipfile,collections,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from prepare_source import locate,sha256


def split_edges(u,v,n,seed,minimum=(4,2,2),target_ratios=(.6,.2,.2)):
    incident=[[] for _ in range(n)]
    for i,(x,y) in enumerate(zip(u,v)):incident[int(x)].append(i);incident[int(y)].append(i)
    degree=np.bincount(np.r_[u,v],minlength=n)
    order=np.argsort(degree,kind='stable'); mins=np.array(minimum)
    for attempt in range(100):
        rng=np.random.default_rng(seed+attempt)
        colour=rng.choice(3,len(u),p=target_ratios).astype(np.int8)
        d=np.array([np.bincount(np.r_[u[colour==c],v[colour==c]],minlength=n) for c in range(3)])
        moves=0
        for _ in range(12):
            changed=0
            for node in order:
                for target in (1,2,0):
                    while d[target,node]<mins[target]:
                        options=[]
                        for edge in incident[node]:
                            old=colour[edge];x,y=u[edge],v[edge]
                            if old!=target and d[old,x]>mins[old] and d[old,y]>mins[old]:
                                options.append((min(d[old,x]-mins[old],d[old,y]-mins[old]),int(edge)))
                        if not options:break
                        best=max(x[0] for x in options)
                        options=[x[1] for x in options if x[0]==best]
                        edge=int(rng.choice(options));old=colour[edge];x,y=u[edge],v[edge]
                        d[old,x]-=1;d[old,y]-=1;d[target,x]+=1;d[target,y]+=1
                        colour[edge]=target;changed+=1;moves+=1
            if np.all(d>=mins[:,None]):
                return colour,d,{'attempt':attempt,'repair_moves':moves,'target':list(target_ratios),'actual_counts':np.bincount(colour,minlength=3).tolist(),'minimum_degrees':d.min(axis=1).tolist()}
            if changed==0:break
    raise RuntimeError('Cannot obtain degree-constrained split; do not claim all-user coverage')


def make_markets(u,v,colour,n,out,config):
    rows=[];stats=[]
    alladj=[set() for _ in range(n)];testadj=[set() for _ in range(n)]
    for x,y,c in zip(u,v,colour):
        alladj[x].add(int(y));alladj[y].add(int(x))
        if c==2:testadj[x].add(int(y));testadj[y].add(int(x))
    summary=[]
    for scheme in ['uniform_all','neighborhood_all','neighborhood_test']:
        adj=testadj if scheme.endswith('test') else alladj
        for seed in config['market_seeds']:
            rng=np.random.default_rng(seed)
            for trial in range(config['markets_per_seed_per_scheme']):
                anchor=int(rng.integers(n))
                if scheme.startswith('uniform'):
                    pool=np.delete(np.arange(n),anchor)
                    members=[anchor]+rng.choice(pool,min(config['market_size_target']-1,n-1),replace=False).tolist()
                else:
                    members=[anchor];seen={anchor};queue=collections.deque([anchor])
                    while queue and len(members)<config['market_size_target']:
                        x=queue.popleft();nei=np.array(sorted(adj[x]),dtype=np.int32);rng.shuffle(nei)
                        for y in nei:
                            y=int(y)
                            if y not in seen:
                                members.append(y);seen.add(y);queue.append(y)
                                if len(members)>=config['market_size_target']:break
                mask=set(members);degrees=[len(adj[x]&mask) for x in members]
                mid=f'{scheme}_{seed}_{trial:03}'
                for node,degree in zip(members,degrees):rows.append((mid,node,node==anchor,degree))
                stats.append(dict(scheme=scheme,seed=seed,market_id=mid,users=len(members),two_plus=int(np.sum(np.array(degrees)>=2)),zero_partners=int(np.sum(np.array(degrees)==0)),focal_degree=degrees[0]))
    pd.DataFrame(rows,columns=['market_id','user_index','is_focal_user','eligible_partners_in_roster']).to_csv(out/'constructed_markets.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    sdf=pd.DataFrame(stats);sdf.to_csv(out/'market_audit.csv',index=False)
    for scheme,g in sdf.groupby('scheme',sort=False):
        summary.append(dict(scheme=scheme,markets=len(g),user_opportunities=int(g.users.sum()),fraction_two_plus=float(g.two_plus.sum()/g.users.sum()),fraction_zero=float(g.zero_partners.sum()/g.users.sum()),focal_fraction_two_plus=float((g.focal_degree>=2).mean()),min_roster_size=int(g.users.min()),max_roster_size=int(g.users.max())))
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cfg=json.loads((a.out/'configs/build.json').read_text());start=time.perf_counter()
    arr=np.load(a.cache/'source_arrays.npz');core=np.load(a.cache/'bounded_core_arrays.npz');uid=arr['uid'];gid=arr['gid'];N=len(uid);M=len(gid)
    own=sparse.load_npz(a.cache/'ownership.npz');base=sparse.load_npz(a.cache/'positive.npz')
    allowed=(arr['positive_count']>=cfg['min_positive_history'])
    sel=allowed&(core['owned_cap100000']>=cfg['minimum_internal_eligible_degree'])
    source_rows=np.flatnonzero(sel);master_uid=uid[sel];n=len(source_rows)
    source_to_master=np.full(N,-1,np.int32);source_to_master[source_rows]=np.arange(n,dtype=np.int32)
    O=own[source_rows].tocsr();O.sort_indices();del own,base
    keys=np.repeat(np.arange(n,dtype=np.uint32),np.diff(O.indptr))*np.uint32(M)+O.indices.astype(np.uint32)
    forever=np.zeros(O.nnz,np.uint32);recent=np.zeros(O.nnz,np.uint32);occ=np.zeros(O.nnz,np.uint16)
    minf=np.full(O.nnz,np.iinfo(np.uint32).max,np.uint32);minr=minf.copy()
    print('Master interactions',O.nnz,flush=True)
    with zipfile.ZipFile(a.archive) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('/users_games.csv'):continue
            print('Aggregate max playtime from',name,flush=True)
            with z.open(name) as f:
                for c in pd.read_csv(f,chunksize=300000,dtype=np.int64):
                    ur,valid=locate(uid,c.user_id.to_numpy());lr=np.full(len(c),-1,np.int32);lr[valid]=source_to_master[ur[valid]];take=lr>=0
                    if not take.any():continue
                    gr,validg=locate(gid,c.game_id.to_numpy()[take]);assert validg.all()
                    key=lr[take].astype(np.uint32)*np.uint32(M)+gr.astype(np.uint32)
                    ix=np.searchsorted(keys,key);assert np.array_equal(keys[ix],key)
                    fv=c.playtime_forever.to_numpy()[take];rv=c.playtime_2weeks.to_numpy()[take]
                    assert np.min(fv)>=0 and np.max(fv)<=np.iinfo(np.uint32).max
                    assert np.min(rv)>=0 and np.max(rv)<=np.iinfo(np.uint32).max
                    np.maximum.at(forever,ix,fv.astype(np.uint32));np.maximum.at(recent,ix,rv.astype(np.uint32))
                    np.minimum.at(minf,ix,fv.astype(np.uint32));np.minimum.at(minr,ix,rv.astype(np.uint32));np.add.at(occ,ix,1)
    assert (occ>0).all()
    aggregation={'raw_selected_rows':int(occ.sum()),'unique_selected_pairs':O.nnz,'duplicate_rows_removed':int(occ.sum()-O.nnz),'conflicting_playtime_pairs':int(((minf!=forever)|(minr!=recent)).sum()),'recent_exceeds_forever':int((recent>forever).sum()),'aggregation':'maximum for each cumulative/recent field, never sum'}
    del keys,minf,minr,occ
    split=np.zeros(O.nnz,np.uint8)
    for i,source_id in enumerate(master_uid):
        lo,hi=O.indptr[i:i+2];pos=np.flatnonzero(forever[lo:hi]>0)+lo
        rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],int(source_id)]));rng.shuffle(pos)
        hv=max(1,int(len(pos)*cfg['positive_history_split'][1]));ht=max(1,int(len(pos)*cfg['positive_history_split'][2]));assert hv+ht<len(pos)
        split[pos]=1;split[pos[:hv]]=2;split[pos[hv:hv+ht]]=3
    games=pd.read_csv(a.cache/'games.csv.gz',keep_default_na=False)
    games.insert(0,'game_index',np.arange(M));games.rename(columns={'id':'source_game_id'},inplace=True)
    games.to_csv(a.out/'data/games.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    pd.DataFrame({'game_index':np.arange(M),'source_game_id':gid}).to_csv(a.out/'data/game_mapping.csv',index=False)
    src_u=arr['eu'];src_v=arr['ev'];summary=[];anomaly_rows=[]
    for view in cfg['views']:
        name=view['name'];cap=view['max_owned_games'];col='owned_cap100000' if cap is None else f'owned_cap{cap}'
        chosen=allowed&(core[col]>=cfg['minimum_internal_eligible_degree'])
        if cap is not None:chosen &= arr['owned_count']<=cap
        indices=np.flatnonzero(chosen);master_rows=source_to_master[indices];assert (master_rows>=0).all()
        mapping=np.full(N,-1,np.int32);mapping[indices]=np.arange(len(indices),dtype=np.int32)
        E=(arr['common']>=cfg['min_shared_multiplayer_tag_games'])&chosen[src_u]&chosen[src_v]
        u=mapping[src_u[E]];v=mapping[src_v[E]];V=len(indices)
        out=a.out/'data'/name;out.mkdir(exist_ok=True)
        C=O[master_rows].tocsr();total=C.nnz
        master_positions=np.concatenate([np.arange(O.indptr[r],O.indptr[r+1],dtype=np.int32) for r in master_rows])
        np.savez(out/'interactions.npz',shape=np.array(C.shape),indptr=C.indptr,game_index=C.indices,playtime_forever=forever[master_positions],playtime_2weeks=recent[master_positions],positive_split=split[master_positions],recent_playtime_valid=recent[master_positions]<=forever[master_positions])
        bad_positions=np.flatnonzero(recent[master_positions]>forever[master_positions])
        for ix in bad_positions:
            local_user=int(np.searchsorted(C.indptr,ix,side='right')-1);mi=master_positions[ix]
            anomaly_rows.append({'view':name,'user_index':local_user,'game_index':int(C.indices[ix]),'playtime_forever':int(forever[mi]),'playtime_2weeks':int(recent[mi]),'handling':'raw_preserved; exclude recent value from model features'})
        print(name,'exported interactions',total,flush=True)
        colour,degs,split_audit=split_edges(u,v,V,cfg['seed'],minimum=tuple(cfg['minimum_friend_degrees_by_split']),target_ratios=tuple(cfg['friend_pair_split_target']));degree=degs.sum(axis=0)
        users=pd.DataFrame({'user_index':np.arange(V),'source_user_id':uid[indices],'master_user_index':master_rows,'owned_games':arr['owned_count'][indices],'positive_games_audit_only':arr['positive_count'][indices],'eligible_friend_degree':degree,'train_friend_degree':degs[0],'validation_friend_degree':degs[1],'test_friend_degree':degs[2]})
        users.to_csv(out/'users.csv',index=False)
        edges=pd.DataFrame({'edge_index':np.arange(len(u)),'user_u':u,'user_v':v,'shared_multiplayer_tag_games':arr['common'][E],'observed_both_directions':arr['both'][E],'pair_split':np.array(['train','validation','test'])[colour],'is_synthetic':False})
        edges.to_csv(out/'friendships.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
        mpidx=arr['mp_idx'];cm=C[:,mpidx].tocsr();width=(len(mpidx)+7)//8;bits=[]
        for i in range(V):
            row=np.zeros(len(mpidx),np.uint8);row[cm.indices[cm.indptr[i]:cm.indptr[i+1]]]=1
            bits.append(int.from_bytes(np.packbits(row,bitorder='little').tobytes(),'little'))
        counts=arr['common'][E];ptr=np.r_[0,np.cumsum(counts,dtype=np.int64)];gix=np.empty(ptr[-1],np.int32)
        same_game_2=np.zeros(V,np.int32)
        for i,(x,y) in enumerate(zip(u,v)):
            shared=bits[x]&bits[y]
            positions=np.flatnonzero(np.unpackbits(np.frombuffer(shared.to_bytes(width,'little'),np.uint8),bitorder='little')[:len(mpidx)])
            assert len(positions)==counts[i]
            gix[ptr[i]:ptr[i+1]]=mpidx[positions]
        np.savez(out/'pair_games.npz',indptr=ptr,game_index=gix)
        # Per-user number of games with >=2 eligible friends: incidence aggregation on the sparse candidates.
        per_user=[[] for _ in range(V)]
        for i,(x,y) in enumerate(zip(u,v)):
            per_user[x].append(i);per_user[y].append(i)
        max_partners=[];games_2=[]
        for incident in per_user:
            gc=np.zeros(M,np.int32)
            for e in incident:gc[gix[ptr[e]:ptr[e+1]]]+=1
            max_partners.append(int(gc.max()));games_2.append(int((gc>=2).sum()))
        users['games_with_2plus_friends']=games_2;users['max_friends_for_one_game']=max_partners
        users.to_csv(out/'users.csv',index=False)
        adj=sparse.csr_matrix((np.ones(2*len(u),bool),(np.r_[u,v],np.r_[v,u])),shape=(V,V))
        comp,labels=connected_components(adj,directed=False)
        market=make_markets(u,v,colour,V,out,cfg)
        entry={'view':name,'max_owned_games':cap,'users':V,'eligible_friend_pairs':len(u),'mean_eligible_friends':float(degree.mean()),'median_eligible_friends':float(np.median(degree)),'min_eligible_friends':int(degree.min()),'max_eligible_friends':int(degree.max()),'fraction_2plus_friends':float((degree>=2).mean()),'user_game_ownerships':int(total),'unique_owned_games':int(np.unique(C.indices).size),'mean_owned_games':float(total/V),'median_owned_games':float(np.median(np.diff(C.indptr))),'friend_game_candidates':int(ptr[-1]),'minimum_shared_multiplayer_games':int(counts.min()),'median_shared_multiplayer_games':float(np.median(counts)),'fraction_users_same_game_2plus_friends':float((np.array(games_2)>0).mean()),'median_games_with_2plus_friends':float(np.median(games_2)),'min_games_with_2plus_friends':int(np.min(games_2)),'connected_components':int(comp),'largest_component_users':int(np.bincount(labels).max()),'source_both_directions_fraction':float(arr['both'][E].mean()),'synthetic_friend_edges':0,'recent_exceeds_forever':int(len(bad_positions)),'pair_split':split_audit,'constructed_market_summary':market}
        (out/'audit.json').write_text(json.dumps(entry,ensure_ascii=False,indent=2));summary.append(entry)
        print(json.dumps(entry,ensure_ascii=False),flush=True)
        del C,master_positions,cm,gix,bits,adj
    for f in ['source_audit.json','core_profiles.csv','bounded_core_profiles.csv','preparation.log']:
        shutil.copy2(a.cache/f,a.out/'audit'/f)
    shutil.copy2(a.cache/'SOURCE_README.md',a.out/'docs/SOURCE_README.md')
    report={'status':'DATASET_BUILT_NOT_MODEL_TESTED','config':cfg,'source_sha256':sha256(a.archive),'playtime_aggregation':aggregation,'views':summary,'elapsed_build_seconds':time.perf_counter()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'labels_generated':False,'constructed_fields':['positive_split','pair_split','market_roster'],'preserved_fields':['anonymized_source_user_id','source_game_id','friendship','ownership','playtime','game_tags']}
    pd.DataFrame(anomaly_rows).to_csv(a.out/'audit/playtime_anomalies.csv',index=False)
    (a.out/'audit/dataset_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    pd.DataFrame([{k:v for k,v in x.items() if not isinstance(v,(list,dict))} for x in summary]).to_csv(a.out/'audit/view_comparison.csv',index=False)
    print('COMPLETE',report['elapsed_build_seconds'],'seconds',flush=True)
if __name__=='__main__':main()
