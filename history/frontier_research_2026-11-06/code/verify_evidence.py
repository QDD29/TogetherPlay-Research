"""Read-only integrity and numerical-contract verification of saved evidence."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

S=Path(__file__).resolve().parents[1]
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def main():
    counts=[]
    for root,expected in [(S/'results',81),(S/'results/joint_semantic',2)]:
        records=[json.loads(x) for x in (root/'runs.jsonl').read_text().splitlines()]
        assert len(records)==expected and len({r['run'] for r in records})==expected
        for r in records:
            assert r['status']=='PASS' and r['seed']==17 and r['swap_error']==0
            p=root/'runs'/r['run']
            assert sha(p/'model.pt')==r['checkpoint_sha256']
            assert sha(p/'market_metrics.csv')==r['metrics_sha256']
            f=pd.read_csv(p/'market_metrics.csv',keep_default_na=False)
            assert (f.exposures<=f.budget).all() and (f.conflicts==0).all()
            assert set(f.regime)=={'A','B'}
            for _,g in f.groupby(['regime','risk']):assert sorted(g.market)==list(range(80))
        counts.append(len(records))
    provenance=read(S/'results/data_provenance.json')
    for file,digest in provenance['candidates'].items():assert sha(S/'cache'/file)==digest
    env=read(S/'results/environment.json')
    assert env['deterministic'] and env['device'].startswith('cuda')
    assert sha(S/'results/source_snapshot/benchmark_executed.py')==env['code_sha256']['benchmark.py']
    assert read(S/'results/real_graph/metadata.json')['status']=='PASS'
    assert all(r['passed'] for r in read(S/'results/real_graph/baseline_comparison.json'))
    for method in ['minilm','genres','tags','tfidf','random']:
        result=read(S/f'results/semantic_coldstart/{method}_result.json')
        assert result['seed']==17 and result['device']=='cuda'
        assert sha(result['embedding_file'])==result['embedding_sha256']
        assert result['metrics']['cold_positive_mixed_catalog']['users']==3744
    protocol=read(S/'protocol.json')
    assert protocol['planned_runs']==81 and protocol['training_seeds']==[17]
    assert sha(S/'protocol.json')==read(S/'results/completion.json')['protocol_sha256']
    old=read(S/'history/superseded_multiseed/archive_note.json')
    assert old['completed']==77 and old['excluded_from_current_comparisons']
    exported=read(S/'demo/export_validation.json')
    assert exported['models']==5 and len(exported['comparisons'])==30
    assert exported['template_sha256']==sha(S/'code/demo_template.html')
    print(json.dumps(dict(status='PASS',cuda_fits=sum(counts),master_seed=17,archived_excluded=77,
        frozen_candidate_files=len(provenance['candidates']),content_methods=5,
        source_snapshot_verified=True,demo_export_cases=30),indent=2))
if __name__=='__main__':main()
