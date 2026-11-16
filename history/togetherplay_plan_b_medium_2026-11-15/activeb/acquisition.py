"""Train-pool-only acquisition and a bounded LLM experimental controller."""
from __future__ import annotations
import random
import torch
from .common import SEED, digest

def acquisition_scores(blocks,contexts,predictions,baseline_predictions,selected_ids,device='cuda',smoke=False):
    if any(b['split']!='train' for b in blocks) or any(c['split']!='train' for c in contexts):
        raise ValueError('Acquisition accepts training candidates only')
    if str(device).split(':')[0]!='cuda' and not smoke:
        raise RuntimeError('Acquisition scoring must run on GPU')
    by={(p['context_id'],p['action']):p for p in predictions}
    base={(p['context_id'],p['action']):p for p in baseline_predictions}
    cs={c['context_id']:c for c in contexts}
    seen_games={cs[cid]['g'] for b in blocks if b['block_id'] in selected_ids for cid in b['context_ids']}
    available=[b for b in blocks if b['block_id'] not in selected_ids]
    values=[]
    for b in available:
        ps=[by[(cid,a)] for cid in b['context_ids'] for a in cs[cid]['legal_actions'] if a!='none']
        member=torch.tensor([p['member_predictions'] for p in ps],device=device)
        means=member.mean(1)
        ref=torch.tensor([base[(p['context_id'],p['action'])]['prediction'] for p in ps],device=device)
        dispersion=member.var(1,unbiased=False).mean().sqrt()
        disagreement=(means-ref).abs().mean()
        gaps=[]
        for cid in b['context_ids']:
            action_values=torch.tensor([by[(cid,a)]['prediction'] for a in cs[cid]['legal_actions']],device=device)
            top=action_values.topk(2).values
            gaps.append((top[0]-top[1]).abs())
        ambiguity=1/(1+torch.stack(gaps).mean())
        coverage=float(any(cs[cid]['g'] not in seen_games for cid in b['context_ids']))
        values.append(torch.stack([dispersion,disagreement,ambiguity,torch.tensor(coverage,device=device)]))
    if not available:
        return []
    matrix=torch.stack(values)
    lo,hi=matrix.min(0).values,matrix.max(0).values
    scaled=(matrix-lo)/(hi-lo).clamp_min(1e-8)
    total=scaled@torch.tensor([.25,.4,.2,.15],device=device)
    raw=matrix.cpu().tolist()
    scores=total.cpu().tolist()
    result=[]
    for b,components,score in zip(available,raw,scores):
        result.append({'block_id':b['block_id'],'score':score,'member_dispersion':components[0],
                       'baseline_disagreement':components[1],'action_ambiguity':components[2],
                       'new_game_coverage':components[3],
                       'games':[{'name':cs[c]['game']['name'],'tags':cs[c]['game']['tags'][:200]} for c in b['context_ids']],
                       'hypothesis':'same pair across games; contrast beyond fixed social offset'})
    return sorted(result,key=lambda r:(-r['score'],r['block_id']))

def select_batch(scores,count,strategy,round_index,teacher=None,history=None):
    if strategy not in ('active_agent','active_score','random') or count<1 or count>len(scores):
        raise ValueError('Invalid acquisition batch')
    ordered=sorted(scores,key=lambda r:r['block_id'])
    rng=random.Random(SEED)
    # All runs use seed17; advance the deterministic stream by round, not a new seed.
    for _ in range(round_index+1):
        rng.shuffle(ordered)
    if strategy=='random':
        chosen=[r['block_id'] for r in ordered[:count]]
        return chosen,{'strategy':strategy,'round':round_index,'selected':chosen,'seed':SEED}
    n_explore=1 if count>1 else 0
    explore=[r['block_id'] for r in ordered[:n_explore]]
    shortlist=[r for r in scores if r['block_id'] not in explore][:max(12,count*3)]
    remaining=count-n_explore
    if strategy=='active_score':
        chosen=explore+[r['block_id'] for r in shortlist[:remaining]]
        return chosen,{'strategy':strategy,'round':round_index,'selected':chosen,'exploration':explore,'seed':SEED}
    if teacher is None:
        raise ValueError('An actual active Agent requires a planner provider')
    schema={'type':'object','properties':{
        'selected_blocks':{'type':'array','items':{'type':'string','enum':[r['block_id'] for r in shortlist]},'minItems':remaining,'maxItems':remaining},
        'rationale':{'type':'string','minLength':1,'maxLength':1200}},'required':['selected_blocks','rationale'],'additionalProperties':False}
    payload={'candidate_blocks':shortlist,'choose_count':remaining,'round':round_index,
             'prior_training_feedback':history or [],'selection_goal':'Reduce decision ambiguity and test game-conditioned social effects; do not seek only positive effects or forced preference reversals.'}
    messages=[{'role':'system','content':'You are a bounded experiment planning agent. Select distinct block IDs from the supplied training-only candidates. Higher disagreement is informative, but balance coverage and avoid redundant games. You do NOT label player behavior, alter personas, access test labels, or change utility rules. Return JSON matching schema.'},
              {'role':'user','content':__import__('json').dumps(payload,ensure_ascii=False)}]
    response=teacher.request_json(messages,schema,'acquisition',{'round':round_index,'input_hash':digest(payload)})
    if response['status']!='valid':
        raise RuntimeError('Planner output invalid; no silent heuristic substitution')
    chosen=response['value']['selected_blocks']
    if len(chosen)!=remaining or len(set(chosen))!=remaining or not set(chosen)<={r['block_id'] for r in shortlist}:
        raise ValueError('Planner selected duplicate/ineligible blocks')
    chosen=explore+chosen
    return chosen,{'strategy':strategy,'round':round_index,'selected':chosen,'exploration':explore,
                   'shortlist':shortlist,'planner':response,'seed':SEED,
                   'feedback_scope':'training labels only; validation/test never shown to planner'}
