"""Recompute Plan C test predictions using bundled IDs, labels and weights."""
from tune_single_round import (
    Dataset, KINDS, OUT, SOURCE, assess, context_index, np, torch, read_jsonl,
)
from activeb.common import read_json


def main():
    torch.set_num_threads(1)
    contexts = context_index()
    rows = [r for r in read_jsonl(SOURCE/'observations.jsonl') if r['split']=='test']
    assert len(rows)==16908
    with np.load(OUT/'backbones/neural.npz') as archive:
        embeddings = {k:archive[k] for k in ('users','games')}
    data = Dataset(rows,contexts,embeddings,'cpu')
    root = OUT.parents[1]
    selection = {}
    for kind in KINDS:
        selection[kind] = {}
        for variant in ('single','ensemble'):
            state = torch.load(root/'weights'/variant/f'{kind}.pt',
                               map_location='cpu',weights_only=True)
            selection[kind][variant] = state['trials']
    mean,std = state['mean'],state['std']
    data.x = (data.x-mean)/std
    assess(data,selection,contexts,state['widths'],mean,std,destination=root/'replay')
    for variant in ('single','ensemble'):
        expected = read_json(root/'results'/variant/'ranking_metrics.json')
        actual = read_json(root/'replay'/variant/'neural/ranking_metrics.json')
        end = actual['end_to_end']
        assert end['n']==400
        for k in ('1','3'):
            for model,metrics in end['scores'][k].items():
                recorded = expected['end_to_end']['scores'][k][model]
                assert all(abs(a-b)<1e-6 for a,b in zip(metrics,recorded))
        print(variant, '400 players, HR/NDCG match')


if __name__=='__main__':
    main()
