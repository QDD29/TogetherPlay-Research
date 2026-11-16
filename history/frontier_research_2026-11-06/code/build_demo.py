"""Export cached CUDA predictions to an offline joint-recommendation demo.

No training or new model inference takes place here. Browser allocation is an
interactive replay of the declared greedy policy, with explicit budget controls.
"""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np

STUDY = Path(__file__).resolve().parents[1]
BASE = STUDY.parent / '.togetherplay_work/baseline'
sys.path.insert(0, str(BASE / 'src'))
from togetherplay.data import Dataset
from togetherplay.simulator import World
from togetherplay.common import read_json
from togetherplay.allocation import greedy, validate_allocation


def main():
    d = Dataset()
    w = World(d, read_json(BASE / 'configs/cpu_rebuild.json'))
    specs = [('tabm', 'TabM 联合评分', 'tabm8', 'base'),
             ('cross', '显式角色交互', 'pair_cross', 'base'),
             ('attention', '跨角色 Token 注意力', 'token_attention', 'base'),
             ('social', '训练好友图增强', 'tabm8', 'social'),
             ('semantic', '游戏语义增强 · 探索', 'tabm8', 'semantic32')]
    files = {}
    for key, label, name, graph in specs:
        run = f'coordination__{name}__mixed__{graph}__s17'
        root = 'results/joint_semantic/runs' if graph == 'semantic32' else 'results/runs'
        files[key] = np.load(STUDY / root / run / 'predictions.npz')
    markets, games, audit = [], {}, []
    for index in range(6):
        raw = np.load(STUDY / 'cache' / f'B_{index:03}.npz')
        c = {k: raw[k] for k in ('u', 'v', 'g', 'a', 'pair', 'context')}
        truth = w.truth(c, 'coordination')['expected']
        means = {key: z[f'B_{index:03}_mean'] for key, z in files.items()}
        stds = {key: z[f'B_{index:03}_std'] for key, z in files.items()}
        roster = raw['roster'].tolist()
        candidates = []
        for i in range(len(c['a'])):
            candidates.append([int(c[k][i]) for k in ('u','v','g','a')] +
                              [float(truth[i])] +
                              [[float(means[key][i]), float(stds[key][i])] for key, *_ in specs])
        for g in np.unique(c['g']):
            row = d.games.iloc[int(g)]
            games[str(int(g))] = {k: str(row.get(k, '') or '') for k in ('name','genres','tags')}
        # Verify every exported model matches saved benchmark decisions at risk0.
        for key, *_ in specs:
            ids = greedy(c, means[key], int(.75*len(roster)), 1., 0.)
            saved = files[key][f'B_{index:03}_selected_risk0.0']
            assert np.array_equal(ids, saved)
            validate_allocation(c, ids, int(.75*len(roster)))
            audit.append(dict(market=index, model=key, exact_saved_selection=True))
        markets.append(dict(id=index, roster=roster, candidates=candidates))
    data = dict(seed=17, family='coordination', regime='B', models=[dict(key=x[0],label=x[1]) for x in specs],
                markets=markets, games=games,
                provenance='Frozen seed17 CUDA predictions; first six B markets by index, without outcome selection.')
    target = STUDY / 'demo'
    target.mkdir(exist_ok=True)
    template = (STUDY / 'code/demo_template.html').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('</','<\\/')
    (target / '一起玩什么_联合推荐沙盘.html').write_text(template.replace('__DEMO_DATA__',payload),encoding='utf-8')
    (target / 'export_validation.json').write_text(json.dumps(dict(status='PASS',comparisons=audit,models=len(specs),markets=6,
        template_sha256=hashlib.sha256((STUDY / 'code/demo_template.html').read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256(payload.encode('utf-8')).hexdigest()),indent=2),encoding='utf-8')
    print(f'Exported 6 fixed markets and {len(specs)} CUDA model variants; {len(audit)} saved selections match exactly.')


if __name__ == '__main__':
    main()
