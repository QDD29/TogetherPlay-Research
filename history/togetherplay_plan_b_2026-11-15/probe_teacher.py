import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
from planb.teacher import CachedTeacher
from planb.environment import settle
ROOT=Path(__file__).resolve().parent
config=json.loads((ROOT/'configs/local.json').read_text(encoding='utf-8'))
config['cache_only']=False
p=dict(availability=[0,1],interest=.8,fatigue=.2,trust=.8,role_preference='support',preferred_difficulty='easy',play_style='cautious',coordination_tolerance=.7)
c=dict(context_id='smoke_only_001',u=0,v=1,g=0,personas={'u':p,'v':{**p,'role_preference':'lead'}},
       pre_memory={'u':'Previously enjoyed cooperative games.','v':'Previously enjoyed cooperative games.'},game={'name':'Synthetic co-op smoke game','tags':['Co-op']},
       rules=dict(slots=[0,1,2],difficulties=['easy','normal'],roles=['support','lead','flexible'],ownership={'u':True,'v':True},friendship=True,multiplayer_evidence=True,solo_allowed=True,min_joint_players=2,max_joint_players=2))
t=CachedTeacher(config,ROOT/'cache/smoke')
results=[]
for a in ['personal','linked']:
    trace=t.simulate(c,a)
    result={'action':a,'trace':trace}
    if trace['status']=='valid':result['outcome']=settle(c,a,trace['final_decisions'])
    results.append(result)
out={'results':results,'metrics':t.metrics}
(ROOT/'audits/teacher_probe.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False),flush=True)
assert all(r['trace']['status']=='valid' for r in results)
