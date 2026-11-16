"""Small-market exact CUDA allocation with an explicit zero-value outside choice."""
import itertools,time
import torch

def occupied(row):return [row['u']] if row['condition']=='solo' else [row['u'],row['v']]

def allocate(rows,key='prediction',method='exact',budget=3,device='cuda',smoke=False):
    if device!='cuda' and not smoke:raise RuntimeError('Formal allocation requires CUDA')
    if method not in ['exact','greedy']:raise ValueError('Unknown optimizer')
    if len({r['context_id'] for r in rows})!=len(rows):raise ValueError('Duplicate candidate')
    if not rows:return {'selected_ids':[],'predicted_total':0.,'actual_total':0.,'focal_actual_total':0.,'seconds':0.,'method':method,'device':device}
    start=time.perf_counter();users=sorted({u for r in rows for u in occupied(r)})
    candidates=[None]+rows
    score=torch.tensor([0.]+[r[key] for r in rows],dtype=torch.float64,device=device)
    costs=torch.tensor([0]+[len(occupied(r)) for r in rows],device=device)
    inc=torch.tensor([[0]*len(users)]+[[int(u in occupied(r)) for u in users] for r in rows],device=device)
    if method=='exact':
        groups=[[0]+[i for i,r in enumerate(candidates) if r and r['u']==u] for u in sorted({r['u'] for r in rows})]
        n=1
        for group in groups:n*=len(group)
        if n>2_000_000:raise ValueError('Market too large for exact CUDA enumeration')
        choices=torch.tensor(list(itertools.product(*groups)),device=device)
        feasible=(costs[choices].sum(1)<=budget)&(inc[choices].sum(1)<=1).all(1)
        values=score[choices].sum(1).masked_fill(~feasible,-torch.inf)
        chosen=[int(i) for i in choices[values.argmax()].tolist() if i]
    else:
        chosen=[];used=torch.zeros(len(users),device=device);spent=0
        for i in (torch.argsort(score[1:]/costs[1:],descending=True,stable=True)+1).tolist():
            if float(score[i])>0 and spent+int(costs[i])<=budget and bool((used+inc[i]<=1).all()):
                chosen.append(i);used+=inc[i];spent+=int(costs[i])
    selected=[candidates[i] for i in chosen]
    people=[u for r in selected for u in occupied(r)]
    if len(people)!=len(set(people)) or len(people)>budget:raise ValueError('Invalid allocation')
    if device=='cuda':torch.cuda.synchronize()
    return {'selected_ids':[r['context_id'] for r in selected],'predicted_total':sum(r[key] for r in selected),
            'actual_total':sum(r['y'] for r in selected),
            'focal_actual_total':sum(r.get('settlement',{}).get('individual_net',{}).get('u',r['y']) for r in selected),
            'seconds':time.perf_counter()-start,'method':method,'device':device}
