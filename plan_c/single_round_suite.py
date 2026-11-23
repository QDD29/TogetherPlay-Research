"""Run the complete scorer comparison, group evaluation and replay checks."""
import argparse
from single_round_model import ROOT,OUT,KINDS,experiment,cohort,np
from single_round_checks import check
from single_round_recommend import evaluate
from activeb.common import read_json,write_json

def duration_validation():
    data=np.load(ROOT.parent/'.togetherplay_work/baseline/data/dense_capped2000/interactions.npz')
    games=data['game_index']
    splits=data['positive_split']
    minutes=np.log1p(data['playtime_forever'].astype(float))
    support=np.bincount(games[(splits==1)&(minutes>0)],minlength=int(data['shape'][1]))
    relevant=list({c['g'] for c in cohort()})
    base=(splits==2)&(minutes>0)&np.isin(games,relevant)
    result={}
    for b in ('empirical','neural'):
        z=np.load(OUT/'backbones'/f'{b}.npz')
        grid=z['grid']
        for label,mask in [('cohort',base),('cohort_lt100',base&(support[games]<100))]:
            err=minutes[mask,None]-z['threshold'][games[mask]]
            losses=np.maximum(grid*err,(grid-1)*err)
            ids=games[mask]
            result[b+'_'+label]=dict(n=len(err),pinball=float(losses.mean()),coverage=(err<=0).mean(0).tolist(),
                macro_pinball=float(np.mean([losses[ids==g].mean() for g in np.unique(ids)])))
    write_json(OUT/'backbones/cohort_validation.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixture',action='store_true')
    args=parser.parse_args()
    folder=OUT/('fixture' if args.fixture else 'openai')
    duration_validation()
    comparison={}
    for backbone in ('lightgcn','empirical','neural'):
        experiment(folder,None if backbone=='lightgcn' else OUT/'backbones'/f'{backbone}.npz')
        for kind in KINDS:
            evaluate(folder,kind,backbone)
        comparison[backbone]=read_json(folder/backbone/'results.json')
    check(args.fixture)
    selected=min(comparison,key=lambda b:comparison[b]['evidence']['validation_regret'])
    write_json(folder/'comparison.json',dict(fixture=args.fixture,backbones=comparison,
                                             selected_by_validation_regret=selected))
