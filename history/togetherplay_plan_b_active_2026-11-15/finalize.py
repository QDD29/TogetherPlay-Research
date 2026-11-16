"""Create a local evidence summary and portable source/results archive (no dependencies)."""
from pathlib import Path
import json
import zipfile
import run
from activeb.common import read_json,write_json,file_hash,verify_original
from activeb.data import verify_pool
from activeb.pipeline import load_dataset

root=Path(__file__).resolve().parent
original=verify_original(root)
pool=verify_pool(root)
models=[]
runs={}
for strategy in ('active_agent','random'):
    folder=root/'runs'/('fixture_'+strategy)
    ds,manifest=load_dataset(folder)
    replay=read_json(folder/'audits/replay.json')
    if replay['new_calls']!=0 or replay['verified_action_rows']!=sum(map(len,ds.values())):
        raise RuntimeError('Replay verification incomplete')
    runs[strategy]={'rows':manifest['row_counts'],'data_hashes':manifest['dataset_hashes'],
                    'replay_new_calls':replay['new_calls'],'label_source':manifest['label_source'],
                    'quality':read_json(folder/'audits/teacher_quality.json'),
                    'logical_cost':read_json(folder/'audits/logical_generation_cost.json')}
    for p in folder.rglob('provenance.json'):
        value=read_json(p)
        if value['device']!='cuda' or value['seed']!=17 or value['cpu_smoke_only']:
            raise RuntimeError('Formal fit device/seed violation')
        complete=read_json(p.parent/'complete.json')
        if any(file_hash(p.parent/name)!=sha for name,sha in complete.items()):
            raise RuntimeError('Checkpoint integrity failure')
        models.append({'path':str(p.relative_to(root)),'kind':value['config']['kind'],
                       'device':value['device'],'gpu':value['gpu'],'seed':value['seed'],
                       'seconds':value['training_wall_seconds'],'parameters':value['scorer_parameters']})
for split in ('validation','test'):
    if runs['active_agent']['data_hashes'][split]!=runs['random']['data_hashes'][split]:
        raise RuntimeError('Strategies use different fixed holdout labels')
testlog=(root/'audits/tests.txt').read_text(encoding='utf-8-sig')
if '\nOK' not in testlog or 'FAILED (' in testlog:
    raise RuntimeError('No passing test transcript')
report={'status':'PASS_LOCAL_INTEGRATION_CLOUD_PENDING_KEY','seed':17,'original':original,'pool':pool,
        'gpu_fits_verified':len(models),'gpu_fits':models,'runs':runs,
        'live_openai_calls':0,'openai_model':'gpt-6-luna','openai_transport':'Responses + strict JSON Schema',
        'api_validation':'Mock HTTP contracts only; live credentials, availability and teacher behavior not yet tested.',
        'no_openai_cache_created':not (root/'cache/openai').exists(),
        'teacher_fixture_warning':'Synthetic deterministic fixture and planner; no human or OpenAI model-quality claim.',
        'optimizer':'CUDA exact enumeration of bounded binary MILP problem; not a generic MILP backend',
        'test_transcript':'audits/tests.txt'}
write_json(root/'audits/final_verification.json',report)
files=[p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.tmp')
       and p.name!='file_manifest.json' and not p.name.startswith('.env')]
write_json(root/'file_manifest.json',{str(p.relative_to(root)):file_hash(p) for p in sorted(files)})
archive=root.parent/'TogetherPlay_PlanB_Active_PTabM_2026-11-15.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files+[root/'file_manifest.json']):
        z.write(p,arcname=str(Path(root.name)/p.relative_to(root)))
archive.with_suffix('.zip.sha256').write_text(file_hash(archive)+'  '+archive.name+'\n',encoding='ascii')
print(json.dumps({'status':report['status'],'gpu_fits':len(models),'original_files':original['verified_files'],
                  'live_openai_calls':0,'archive':str(archive),'archive_bytes':archive.stat().st_size},ensure_ascii=False,indent=2))
