"""Stream the supplied Steam archive; construct a topology/ownership cache.
No user identities are inferred, and no source code from the archive is executed.
"""
from __future__ import annotations
import argparse, ast, hashlib, json, time, zipfile, resource
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import networkx as nx

MP_TAGS = {'Multiplayer', 'Co-op', 'Online Co-Op', 'Online PvP'}

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def locate(a:np.ndarray, x:np.ndarray):
    p=np.searchsorted(a,x)
    ok=(p<len(a))
    ok[ok] &= a[p[ok]]==x[ok]
    return p,ok

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args(); a.cache.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter(); report={'source_sha256':sha256(a.archive),'selection_uses_outcomes':False}
    with zipfile.ZipFile(a.archive) as z:
        names=sorted(z.namelist())
        u=pd.concat([pd.read_csv(z.open(n)) for n in names if n.endswith('/users.csv')],ignore_index=True)
        uid=np.sort(u['id'].unique().astype(np.int64)); N=len(uid)
        report.update(user_rows=len(u),unique_users=N,user_duplicate_rows=len(u)-N)
        games=pd.concat([pd.read_csv(z.open(n),keep_default_na=False) for n in names if n.endswith('/games.csv')],ignore_index=True)
        report['game_duplicate_ids']=int(games.id.duplicated().sum())
        if report['game_duplicate_ids']: raise ValueError('Duplicate game IDs need explicit reconciliation')
        games=games.sort_values('id').reset_index(drop=True)
        gid=games.id.to_numpy(np.int64)
        def tags(s):
            try: v=ast.literal_eval(s)
            except (ValueError,SyntaxError): return []
            return v if isinstance(v,list) else []
        games['tags_list']=games.tags.map(tags)
        games['multiplayer_tag_proxy']=games.tags_list.map(lambda x:bool(set(x)&MP_TAGS))
        mp_idx=np.flatnonzero(games.multiplayer_tag_proxy.to_numpy())
        games.drop(columns='tags_list').to_csv(a.cache/'games.csv.gz',index=False)
        report.update(unique_games=len(gid),multiplayer_tag_games=len(mp_idx),multiplayer_tag_rule=sorted(MP_TAGS))
        (a.cache/'SOURCE_README.md').write_bytes(z.read('hf/README.md'))
        rr=[]; cc=[]; pr=[]; pc=[]
        report['interaction_rows']=0; report['unknown_user_interactions']=0;report['unknown_game_interactions']=0
        report['invalid_playtime_rows']=0
        for n in names:
            if not n.endswith('/users_games.csv'): continue
            print('Reading',n,flush=True)
            with z.open(n) as f:
                for c in pd.read_csv(f,chunksize=300_000,dtype=np.int64):
                    r,ok_u=locate(uid,c.user_id.to_numpy());j,ok_g=locate(gid,c.game_id.to_numpy());ok=ok_u&ok_g
                    report['interaction_rows']+=len(c)
                    report['unknown_user_interactions']+=int((~ok_u).sum())
                    report['unknown_game_interactions']+=int((~ok_g).sum())
                    invalid=(c.playtime_forever.to_numpy()<0)|(c.playtime_2weeks.to_numpy()<0)
                    report['invalid_playtime_rows']+=int(invalid.sum())
                    rr.append(r[ok].astype(np.int32));cc.append(j[ok].astype(np.int32))
                    pos=ok&(c.playtime_forever.to_numpy()>0)&(~invalid)
                    pr.append(r[pos].astype(np.int32));pc.append(j[pos].astype(np.int32))
        r=np.concatenate(rr);c=np.concatenate(cc);del rr,cc
        own=sparse.coo_matrix((np.ones(len(r),bool),(r,c)),shape=(N,len(gid))).tocsr();del r,c
        r=np.concatenate(pr);c=np.concatenate(pc);del pr,pc
        positive=sparse.coo_matrix((np.ones(len(r),bool),(r,c)),shape=own.shape).tocsr();del r,c
        report.update(unique_ownerships=own.nnz,unique_positive_playtime_pairs=positive.nnz)
        report['duplicate_ownership_rows']=report['interaction_rows']-own.nnz-report['unknown_user_interactions']-report['unknown_game_interactions']
        print('Saving ownership cache', own.nnz, flush=True)
        sparse.save_npz(a.cache/'ownership.npz',own,compressed=False)
        print('Saving positive cache', positive.nnz, flush=True)
        sparse.save_npz(a.cache/'positive.npz',positive,compressed=False)
        om=own[:,mp_idx].tocsr()
        width=(len(mp_idx)+7)//8;bits=[]
        for i in range(N):
            row=np.zeros(len(mp_idx),dtype=np.uint8)
            row[om.indices[om.indptr[i]:om.indptr[i+1]]]=1
            bits.append(int.from_bytes(np.packbits(row,bitorder='little').tobytes(),'little'))
        keys=[];direct=[]; report['friend_rows']=0;report['friend_rows_outside_observed_users']=0;report['friend_self_rows']=0
        for n in names:
            if not n.endswith('/friends.csv'):continue
            print('Reading',n,flush=True)
            with z.open(n) as f:
                for c in pd.read_csv(f,chunksize=400_000,dtype=np.int64):
                    r,ok_u=locate(uid,c.user1.to_numpy());s,ok_v=locate(uid,c.user2.to_numpy());ok=ok_u&ok_v
                    report['friend_rows']+=len(c);report['friend_rows_outside_observed_users']+=int((~ok).sum())
                    report['friend_self_rows']+=int((ok&(r==s)).sum());ok &= r!=s
                    r=r[ok];s=s[ok]
                    keys.append(np.minimum(r,s)*N+np.maximum(r,s));direct.append(r*N+s)
        key=np.unique(np.concatenate(keys));dk=np.unique(np.concatenate(direct));del keys,direct
        eu=key//N;ev=key%N
        both=np.isin(eu*N+ev,dk)&np.isin(ev*N+eu,dk)
        common=np.fromiter(((bits[int(x)]&bits[int(y)]).bit_count() for x,y in zip(eu,ev)),dtype=np.int32,count=len(eu))
        counts=np.diff(positive.indptr); owned=np.diff(own.indptr);mpowned=np.diff(om.indptr)
        report.update(internal_friend_pairs=len(eu),internal_friend_pairs_both_directions=int(both.sum()),users_at_least_10_positive_games=int((counts>=10).sum()))
        np.savez_compressed(a.cache/'source_arrays.npz',uid=uid,gid=gid,mp_idx=mp_idx,eu=eu,ev=ev,common=common,both=both,positive_count=counts,owned_count=owned,mp_owned_count=mpowned)
        rows=[];core_arrays={}
        for threshold in [1,3,5,10]:
            take=(common>=threshold)&(counts[eu]>=10)&(counts[ev]>=10)
            G=nx.Graph();G.add_nodes_from(np.flatnonzero(counts>=10).tolist());G.add_edges_from(zip(eu[take].tolist(),ev[take].tolist()))
            co=nx.core_number(G);coarr=np.zeros(N,dtype=np.int32)
            for node,value in co.items():coarr[node]=value
            core_arrays[f'core_common{threshold}']=coarr
            print('minimum shared',threshold,'edges',take.sum(),'maxcore',coarr.max(),flush=True)
            for k in [0,2,3,5,10,15,20,25,30,40,50,75,100]:
                members=(counts>=10)&(coarr>=k)
                edges=take&members[eu]&members[ev]
                deg=np.bincount(np.r_[eu[edges],ev[edges]],minlength=N)[members]
                if len(deg)==0:continue
                rows.append(dict(min_shared_games=threshold,minimum_core_degree=k,users=int(members.sum()),edges=int(edges.sum()),mean_degree=float(deg.mean()),median_degree=float(np.median(deg)),min_degree=int(deg.min()),max_degree=int(deg.max()),users_with_2plus_partners=float((deg>=2).mean())))
        np.savez_compressed(a.cache/'core_arrays.npz',**core_arrays)
        pd.DataFrame(rows).to_csv(a.cache/'core_profiles.csv',index=False)
    report.update(elapsed_seconds=time.perf_counter()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (a.cache/'source_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
