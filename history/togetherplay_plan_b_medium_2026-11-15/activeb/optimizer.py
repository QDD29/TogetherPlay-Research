"""CUDA decision layer for the original binary allocation problem.

Exact bounded enumeration solves the same 0/1 MILP feasible set for small markets;
it is NOT a general GPU MILP solver. Refuse oversized markets rather than CPU fallback.
"""
from __future__ import annotations
import math
import time
import torch
from .environment import EXPOSURE_UNITS

def reserved_users(row):
    return () if row['action']=='none' else (row['u'],) if row['action']=='personal' else (row['u'],row['v'])

def check_feasible(rows,budget):
    users=[u for r in rows for u in reserved_users(r)]
    contexts=[r['context_id'] for r in rows if r['action']!='none']
    return len(users)==len(set(users)) and len(contexts)==len(set(contexts)) and sum(EXPOSURE_UNITS[r['action']] for r in rows)<=budget

def optimize(rows,budget,method='milp',score_key='prediction',device='cuda',smoke=False,max_combinations=2_000_000):
    target=torch.device(device)
    if target.type!='cuda' and not smoke:
        raise RuntimeError('Formal allocation requires CUDA; CPU smoke only')
    if target.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    if not math.isfinite(budget) or budget<0 or method not in ('milp','greedy'):
        raise ValueError('Invalid allocation request')
    if len({(r['context_id'],r['action']) for r in rows})!=len(rows):
        raise ValueError('Duplicate candidate')
    if any(not math.isfinite(float(r[score_key])) for r in rows):
        raise ValueError('Nonfinite score')
    if any(r['action']=='none' and abs(float(r[score_key]))>1e-9 for r in rows):
        raise ValueError('No recommendation must score zero')
    started=time.perf_counter()
    active=sorted([r for r in rows if r['action']!='none'],key=lambda r:(r['context_id'],r['action']))
    # Index zero is an explicit empty alternative with no reserved users or exposure.
    candidates=[None]+active
    users=sorted({u for r in active for u in reserved_users(r)})
    scores=torch.tensor([0.]+[float(r[score_key]) for r in active],device=target,dtype=torch.float64)
    costs=torch.tensor([0]+[EXPOSURE_UNITS[r['action']] for r in active],device=target)
    incidence=torch.tensor([[0]*len(users)]+[[int(u in reserved_users(r)) for u in users] for r in active],device=target,dtype=torch.int16)
    selected=[]
    combinations=0
    if method=='greedy':
        priority=scores[1:]/costs[1:].clamp_min(1)
        order=(torch.argsort(priority,descending=True,stable=True)+1).tolist()
        occupied=torch.zeros(len(users),device=target,dtype=torch.int16)
        spent=torch.zeros((),device=target,dtype=torch.int64)
        chosen_contexts=set()
        for idx in order:
            if candidates[idx]['context_id'] in chosen_contexts:
                continue
            if bool((scores[idx]>0)&(spent+costs[idx]<=budget)&torch.all(occupied+incidence[idx]<=1)):
                selected.append(idx)
                occupied+=incidence[idx]
                spent+=costs[idx]
                chosen_contexts.add(candidates[idx]['context_id'])
        status='heuristic'
    else:
        groups=[[0]+[i for i,r in enumerate(candidates) if r is not None and r['context_id']==cid]
                for cid in sorted({r['context_id'] for r in active})]
        combinations=math.prod(map(len,groups))
        if combinations>max_combinations:
            raise ValueError(f'Exact CUDA allocation needs {combinations} combinations, above limit {max_combinations}; use smaller markets')
        best_value=0.
        for start in range(0,combinations,32768):
            index=torch.arange(start,min(start+32768,combinations),device=target,dtype=torch.int64)
            chosen=[]
            divisor=1
            for group in groups:
                table=torch.tensor(group,device=target,dtype=torch.int64)
                chosen.append(table[(index//divisor)%len(group)])
                divisor*=len(group)
            if not chosen:
                break
            choice=torch.stack(chosen,dim=1)
            feasible=(costs[choice].sum(1)<=budget)&(incidence[choice].sum(1)<=1).all(1)
            values=scores[choice].sum(1).masked_fill(~feasible,-torch.inf)
            val,where=values.max(0)
            if float(val)>best_value+1e-12:
                best_value=float(val)
                selected=[i for i in choice[where].tolist() if i!=0]
        status='optimal'
    chosen=[candidates[i] for i in selected]
    if not check_feasible(chosen,budget):
        raise RuntimeError('Allocation invalid')
    if target.type=='cuda':
        torch.cuda.synchronize(target)
    return {'method':method,'solver':'cuda_bounded_exact_binary_enumeration' if method=='milp' else 'cuda_greedy',
            'status':status,'selected':chosen,'selected_ids':[(r['context_id'],r['action']) for r in chosen],
            'predicted_total':sum(float(r[score_key]) for r in chosen),
            'actual_total':sum(float(r['y']) for r in chosen) if all('y' in r for r in rows) else None,
            'exposure_used':sum(EXPOSURE_UNITS[r['action']] for r in chosen),'budget':budget,
            'enumerated_combinations':combinations,'device':str(target),'seconds':time.perf_counter()-started}

def full_teacher_oracle(rows,market,**kwargs):
    if {r['context_id'] for r in rows}!=set(market['context_ids']):
        raise ValueError('Incomplete market')
    for cid in market['context_ids']:
        rs=[r for r in rows if r['context_id']==cid]
        if {r['action'] for r in rs}!=set(market['legal_actions_by_context'][cid]) or any('y' not in r for r in rs):
            raise ValueError('Oracle requires all legal labels')
    return optimize(rows,market['budget'],score_key='y',**kwargs)
