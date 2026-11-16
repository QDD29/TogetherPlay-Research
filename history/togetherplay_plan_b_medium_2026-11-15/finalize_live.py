"""Verify frozen GPU results and package this medium experiment, excluding secrets."""
from pathlib import Path
import json
import zipfile
import run  # Existing CUDA overlay, no dependency installation.
from activeb.common import read_json,write_json,file_hash,verify_original
from activeb.pipeline import load_dataset
from activeb.data import verify_pool
from monitor import snapshot

root=Path(__file__).resolve().parent
report=read_json(root/'reports/formal_results.json')
if report['status']!='FORMAL_MEDIUM_COMPLETE':raise RuntimeError('Formal report missing')
original=verify_original(root)
pool=verify_pool(root)
fits=[]
for strategy in ('active_agent','active_score','random'):
    folder=root/'runs'/('openai_'+strategy)
    ds,manifest=load_dataset(folder)
    replay=read_json(folder/'audits/replay.json')
    if replay['new_calls']!=0 or replay['verified_action_rows']!=sum(map(len,ds.values())):
        raise RuntimeError('Replay incomplete')
    contract=read_json(folder/'run_contract.json')
    if contract['provider']['reasoning_effort']!='medium':raise RuntimeError('Wrong reasoning effort')
    for p in folder.rglob('provenance.json'):
        value=read_json(p)
        if value['device']!='cuda' or value['seed']!=17 or value['cpu_smoke_only']:
            raise RuntimeError('Formal device/seed violation')
        complete=read_json(p.parent/'complete.json')
        if any(file_hash(p.parent/name)!=sha for name,sha in complete.items()):raise RuntimeError('Checkpoint mismatch')
        fits.append({'path':str(p.relative_to(root)),'kind':value['config']['kind'],
                     'device':value['device'],'gpu':value['gpu'],'seed':value['seed']})
testlog=(root/'audits/tests.txt').read_text(encoding='utf-8-sig')
if '\nOK' not in testlog or 'FAILED (' in testlog:raise RuntimeError('Tests not passed')
state=snapshot()
if state['api']['unresolved_call_keys']:raise RuntimeError('Unresolved requests in cache')
write_json(root/'audits/final_verification.json',{'status':'FORMAL_MEDIUM_COMPLETE','original':original,
    'pool':pool,'gpu_fits_verified':len(fits),'fits':fits,'api':state['api'],
    'test_log':'audits/tests.txt','user_authorized_external_experiment_data':True,
    'teacher':'Frozen synthetic Luna outputs, not actual human outcomes'})
files=[p for p in root.rglob('*') if p.is_file() and not {'__pycache__','tmp','.togetherplay_secrets'} & set(p.parts)
    and p.suffix not in ('.pyc','.tmp','.key') and not p.name.startswith('.env')
    and p.name not in ('file_manifest.json','coordinator_status.json','formal_runner.log')]
write_json(root/'file_manifest.json',{str(p.relative_to(root)):file_hash(p) for p in sorted(files)})
archive=root.parent/'TogetherPlay_PlanB_Luna_Medium_2026-11-15.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files+[root/'file_manifest.json']):z.write(p,arcname=str(Path(root.name)/p.relative_to(root)))
archive.with_suffix('.zip.sha256').write_text(file_hash(archive)+'  '+archive.name+'\n',encoding='ascii')
print(json.dumps({'status':'FORMAL_MEDIUM_COMPLETE','gpu_fits':len(fits),'archive':str(archive)},ensure_ascii=False))
