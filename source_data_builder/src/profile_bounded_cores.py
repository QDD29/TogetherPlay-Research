"""Select library-size-bounded cores using only source topology/ownership, never outcomes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--config',type=Path,required=True);a=p.parse_args()
    cfg=json.loads(a.config.read_text());x=np.load(a.cache/'source_arrays.npz');N=len(x['uid']);u=x['eu'];v=x['ev'];rows=[];cores={}
    caps=sorted({500,1000,2000,5000,100000}|{z['max_owned_games'] or 100000 for z in cfg['views']})
    for cap in caps:
        allowed=(x['positive_count']>=cfg['min_positive_history'])&(x['owned_count']<=cap)
        valid=(x['common']>=cfg['min_shared_multiplayer_tag_games'])&allowed[u]&allowed[v]
        G=nx.Graph();G.add_nodes_from(np.flatnonzero(allowed).tolist());G.add_edges_from(zip(u[valid].tolist(),v[valid].tolist()))
        co=np.zeros(N,np.int32)
        for i,k in nx.core_number(G).items():co[i]=k
        cores[f'owned_cap{cap}']=co
        for k in sorted({5,10,15,20,30,cfg['minimum_internal_eligible_degree']}):
            chosen=allowed&(co>=k);ee=valid&chosen[u]&chosen[v];d=np.bincount(np.r_[u[ee],v[ee]],minlength=N)[chosen]
            if len(d):rows.append(dict(owned_cap=cap,core=k,users=int(chosen.sum()),edges=int(ee.sum()),mean_degree=float(d.mean()),min_degree=int(d.min()),median_degree=float(np.median(d)),mean_owned=float(x['owned_count'][chosen].mean()),median_owned=float(np.median(x['owned_count'][chosen])),candidates=int(x['common'][ee].sum())))
    pd.DataFrame(rows).to_csv(a.cache/'bounded_core_profiles.csv',index=False)
    np.savez_compressed(a.cache/'bounded_core_arrays.npz',**cores)
if __name__=='__main__':main()
