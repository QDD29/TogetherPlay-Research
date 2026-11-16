"""Minimal hypothetical session settlement. No hidden personality reward rules."""
from activeb.environment import _validate_decision

VERSION='socialb-net-expected-satisfaction-v1'
OUTSIDE=.35
COST={'personal':.025,'linked':.062}

def settle(context, trace):
    if trace['status']!='valid':raise ValueError('Invalid simulated trace')
    action=context['action'];roles=['u'] if action=='personal' else ['u','v']
    ds={}
    for decision in trace['final_decisions']:
        _validate_decision(decision,context['rules'])
        if decision['role'] not in roles or decision['role'] in ds:raise ValueError('Unexpected/duplicate player')
        ds[decision['role']]=decision
    accepts=all(r in ds and ds[r]['decision']=='accept' for r in roles)
    participate=accepts and (action=='personal' or ds['u']['difficulty']==ds['v']['difficulty'])
    # An unsuccessful joint offer does not silently become a solo offer.
    individual={r:(ds[r]['preference_satisfaction']-OUTSIDE if participate else 0.)-COST[action]/len(roles) for r in roles}
    return {'version':VERSION,'y':sum(individual.values()),'participation':int(participate),
            'individual_net':individual,'expected_satisfaction':{r:ds[r]['preference_satisfaction'] for r in roles if r in ds},
            'state':'joint' if participate and action=='linked' else 'u_only' if participate else 'none',
            'cost':COST[action], 'outside_option':OUTSIDE,
            'interpretation':'Expected satisfaction under fictional sessions; not observed human experience.'}
