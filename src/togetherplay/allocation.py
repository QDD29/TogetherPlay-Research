from __future__ import annotations
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix,vstack
from .simulator import EXPOSURES

def greedy(c,scores,budget,alpha=0.,penalty=0.,mode='joint'):
    value=np.array(scores,dtype=float,copy=True);a=c['a'];u=c['u'];v=c['v'];cost=EXPOSURES[a];pair=a>=2
    value[pair]-=penalty
    if mode=='personal':value[pair]=-np.inf
    elif mode=='fixed_partner':
        fixed={}
        for i in np.flatnonzero(pair):
            for x,y in [(u[i],v[i]),(v[i],u[i])]:fixed[x]=min(fixed.get(x,y),y)
        allowed=np.array([(not pp) or (fixed.get(x)==y and fixed.get(y)==x) for x,y,pp in zip(u,v,pair)])
        value[~allowed]=-np.inf
    elif mode=='invite_only':value[a>=4]=-np.inf
    elif mode=='double_only':value[np.isin(a,[2,3])]=-np.inf
    elif mode!='joint':raise ValueError(mode)
    value[a==0]=-np.inf
    priority=value/np.maximum(cost,1)**alpha
    order=np.lexsort((np.arange(len(a)),-priority));taken=set();selected=[];remaining=int(budget)
    for i in order:
        if value[i]<=0 or not np.isfinite(value[i]):continue
        users=(int(u[i]),int(v[i])) if pair[i] else (int(u[i]),)
        if cost[i]<=remaining and not any(j in taken for j in users):
            selected.append(int(i));taken.update(users);remaining-=int(cost[i])
    return np.asarray(selected,np.int32)

def exact(c,scores,budget,mode='joint',time_limit=10.):
    a=c['a'];eligible=(a>0)&(np.asarray(scores)>0)
    if mode=='personal':eligible &= a==1
    ids=np.flatnonzero(eligible)
    if not len(ids):return ids,dict(status=0,success=True,gap=0.,objective=0.,message='Empty positive candidate set')
    users=np.unique(np.r_[c['u'],c['v']]);mapping={int(u):i for i,u in enumerate(users)}
    row=[];col=[]
    for j,i in enumerate(ids):
        row.append(mapping[int(c['u'][i])]);col.append(j)
        if a[i]>=2 and c['v'][i]!=c['u'][i]:row.append(mapping[int(c['v'][i])]);col.append(j)
    A=coo_matrix((np.ones(len(row)),(row,col)),shape=(len(users),len(ids))).tocsr()
    A=vstack([A,EXPOSURES[a[ids]][None,:]]).tocsr();limit=np.r_[np.ones(len(users)),budget]
    result=milp(-np.asarray(scores)[ids],integrality=np.ones(len(ids)),bounds=Bounds(0,1),constraints=LinearConstraint(A,0,limit),options={'time_limit':time_limit,'mip_rel_gap':1e-7})
    chosen=ids[result.x>.5] if result.x is not None else np.empty(0,int)
    info=dict(status=int(result.status),success=bool(result.success),gap=float(getattr(result,'mip_gap',np.nan)),objective=float(np.asarray(scores)[chosen].sum()),message=str(result.message))
    return chosen.astype(np.int32),info

def validate_allocation(c,chosen,budget):
    a=c['a'][chosen];used=[]
    for i in chosen:
        used.append(int(c['u'][i]))
        if c['a'][i]>=2:used.append(int(c['v'][i]))
    assert len(used)==len(set(used)), 'User conflict'
    assert int(EXPOSURES[a].sum())<=budget,'Exposure budget exceeded'
    return dict(actions=len(chosen),users=len(used),exposures=int(EXPOSURES[a].sum()))
