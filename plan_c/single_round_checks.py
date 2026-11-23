"""Recheck cache-independent invariants and batch-versus-user replay."""
from collections import Counter, defaultdict
from single_round_recommend import recommend
from single_round_model import OUT, ROOT, KINDS, read_jsonl, torch, Scorer, features, cohort, np
from single_round import catalog
from activeb.common import read_json,write_json


def check(fixture):
    folder=OUT/('fixture' if fixture else 'openai')
    rows=read_jsonl(folder/'observations.jsonl')
    contexts={c['context_id']:c for c in cohort()}
    official=read_json(ROOT/'audits/official_mode_checks.json')
    seen=set()
    split_users=defaultdict(set)
    for r in rows:
        c=contexts[r['context_id']]
        key=(r['context_id'],r['mode'],r['repeat'])
        assert key not in seen
        seen.add(key)
        assert r['mode'] in catalog(c,official)
        answers=r['answers']
        assert set(answers)==({'u'} if c['v']<0 else {'u','v'})
        assert r['joined']==all(a['accept'] for a in answers.values())
        assert r['experience']==r['joined']*answers['u']['satisfaction']
        split_users[r['split']].add(c['u'])
    for c in contexts.values():
        for m in catalog(c,official):
            for repeat in range(2 if c['split']=='test' else 1):
                assert (c['context_id'],m,repeat) in seen
    assert not (split_users['train'] & split_users['test'] or split_users['validation'] & split_users['test']
                or split_users['train'] & split_users['validation'])
    # Directly exercise branch locality while holding the shared base fixed.
    state=torch.load(folder/'lightgcn/evidence.pt',weights_only=True,map_location='cpu')
    model=Scorer(state['widths'],'evidence')
    model.load_state_dict(state['model'])
    model.head=torch.nn.Identity()
    dims=state['widths']
    torch.manual_seed(17)
    x=torch.randn(2,sum(dims))
    x[1]=x[0]
    x[1,dims[0]:sum(dims[:2])]+=1
    def corrections(j):
        out=model(x,j)
        return torch.logit(out.clamp(1e-7,1-1e-7))-model.base(x).relu()[:,None]
    delta=corrections(torch.ones(2,1))
    assert torch.allclose(delta[0,[0,2,3]],delta[1,[0,2,3]],atol=2e-5)
    assert corrections(torch.zeros(2,1))[:,1:3].abs().max()<2e-5
    for user in sorted(split_users['test']):
        replay=recommend(folder,'evidence',user,'lightgcn')
        expected=read_json(folder/'lightgcn/evidence_recommendations.json')[str(user)]
        assert len(replay)==len(expected)
        for a,b in zip(replay,expected):
            assert a['game']==b['game'] and a['mode']==b['mode'] and abs(a['score']-b['score'])<1e-5
    report=dict(contexts=len(contexts),rows=len(rows),blocks=len({r['block_id'] for r in rows}),
                observations_by_split=dict(Counter(r['split'] for r in rows)),test_users=len(split_users['test']),
                multichoice_contexts=sum(len(catalog(c,official))>1 for c in contexts.values()),
                checks=['qualified catalog','one response per player','settlement','complete coverage',
                        'split isolation','branch locality','solo masking','per-user replay'])
    write_json(folder/'checks.json',report)
    print(report)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixture',action='store_true')
    check(parser.parse_args().fixture)
