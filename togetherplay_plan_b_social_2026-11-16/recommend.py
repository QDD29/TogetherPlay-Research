"""No-LLM CUDA scoring for a study user's frozen eligible candidate set."""
import argparse,json
import run as bootstrap
import torch
from activeb.common import read_jsonl,read_json
from socialb.data import features
from socialb.student import load,predict,KINDS

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--user',type=int)
    parser.add_argument('--model',choices=KINDS,default='friend_editor')
    parser.add_argument('--provider',choices=['openai','fixture','openai_verified','fixture_verified'],default='openai_verified')
    parser.add_argument('--top-k',type=int,default=3)
    parser.add_argument('--solo-only',action='store_true')
    args=parser.parse_args()
    if args.top_k<1:raise ValueError('top-k must be positive')
    project=bootstrap.PROJECT;cs=read_jsonl(project/'data/contexts.jsonl')
    audit_path=project/'audits/official_mode_checks.json'
    modes=read_json(audit_path) if audit_path.exists() else {}
    user=args.user if args.user is not None else next(c['u'] for c in cs if c['split']=='test')
    options=[c for c in cs if c['u']==user and (not args.solo_only or c['condition']=='solo')]
    before=len(options)
    options=[c for c in options if (modes.get(str(c['g']),{}).get('status')=='available' and
       modes[str(c['g'])].get('single_player' if c['condition']=='solo' else 'multiplayer',False))]
    if not options:raise ValueError('No frozen eligible candidates for this study user')
    # Placeholder labels satisfy the tensor container only; they never enter forward().
    rows=[features(c)|{'y':0.,'participation':0} for c in options]
    model=load(project/'runs'/args.provider/'models'/args.model/'model.pt')
    _,_,_,cold_seconds=predict(model,rows)
    ys,ps,ds,seconds=predict(model,rows)
    order=torch.argsort(torch.tensor(ys,device='cuda'),descending=True,stable=True)[:args.top_k].tolist()
    result={'user':user,'scope':'Three frozen study games and two real eligible friends per game; not a whole-catalog serving benchmark.',
      'model':args.model,'trained_on':args.provider,'new_llm_calls':0,'device':'cuda','warm_gpu_forward_seconds':seconds,'first_gpu_forward_seconds':cold_seconds,
      'mode_filter':'Official Steam categories required; unknown or mode-ineligible alternatives excluded.','filtered_alternatives':before-len(options),
      'outside_choice':{'description':'No recommendation','net_reward':0.},
      'alternatives':[{'game':options[i]['game']['name'],'game_id':options[i]['g'],'condition':options[i]['condition'],
        'friend':None if options[i]['v']<0 else options[i]['v'],'predicted_net_reward':ys[i],
        'predicted_participation':ps[i],'friend_edit_norm':ds[i]} for i in order]}
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
