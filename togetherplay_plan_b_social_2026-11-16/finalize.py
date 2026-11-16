"""Read-only verification, compact reproducibility record, and local archive."""
import sys,os,json,hashlib,zipfile,subprocess
os.environ.setdefault('PYTHONUTF8','1')
sys.stdout.reconfigure(encoding='utf-8');sys.stderr.reconfigure(encoding='utf-8')
from pathlib import Path
PROJECT=Path(__file__).resolve().parent;WORKSPACE=PROJECT.parent
sys.path.insert(0,str(PROJECT))
from activeb.common import read_json,read_jsonl,write_json,write_text,file_hash,digest
from activeb.teacher import FrozenCache
from activeb.providers import ProviderError

def main():
    results=read_json(PROJECT/'reports/openai/results.json')
    principal=read_json(PROJECT/'reports/openai_verified/results.json')
    cohort=read_json(PROJECT/'runs/openai_verified/cohort_summary.json')
    replay=read_json(PROJECT/'runs/openai/replay.json')
    if replay['new_calls']!=0 or replay['rows']!=1080:raise ValueError('Full zero-call replay required')
    verify=subprocess.run([sys.executable,'-B',str(PROJECT/'run.py'),'verify'],capture_output=True,text=True,encoding='utf-8')
    if verify.returncode:raise RuntimeError(verify.stderr)
    tests=subprocess.run([sys.executable,'-B',str(PROJECT/'run.py'),'test'],capture_output=True,text=True,encoding='utf-8')
    write_text(PROJECT/'audits/tests.log',tests.stdout+tests.stderr)
    if tests.returncode:raise RuntimeError('Final tests failed')
    cache=FrozenCache(PROJECT/'cache/openai/teacher.sqlite3')
    with cache.connect() as db:entries=db.execute('SELECT kind,key,status FROM entries').fetchall()
    for kind,key,status in entries:
        if status=='started':raise RuntimeError('Unresolved in-flight call')
        try:cache.get(kind,key)
        except ProviderError:
            if status!='failed':raise
        if status=='failed' and kind=='call' and cache.get('recovery',key) is None:raise RuntimeError('Unresolved failed call')
    datasets=[]
    for split in ['train','validation','test']:datasets+=read_jsonl(PROJECT/'runs/openai/datasets'/f'{split}.jsonl')
    if len(datasets)!=1080 or {r['label_source'] for r in datasets}!={'frozen_llm_simulation'}:raise ValueError('Wrong label provenance')
    if any(r['teacher_trace']['fingerprint']['model']!='gpt-6-luna' or r['teacher_trace']['fingerprint']['reasoning_effort']!='medium' for r in datasets):raise ValueError('Mixed teacher model or effort')
    for kind,r in results['models'].items():
        if r['solo_delta_max']!=0:raise ValueError('Solo residual not zero')
        if r['training']['config']['seed']!=17 or '5070' not in r['training']['gpu']:raise ValueError('Unexpected training hardware or seed')
    for kind,r in principal['models'].items():
        if r['solo_delta_max']!=0 or r['training']['config']['seed']!=17 or '5070' not in r['training']['gpu']:raise ValueError('Invalid principal model contract')
    linkage=read_json(PROJECT/'runs/openai_verified/cohort_contract.json')
    if file_hash(PROJECT/'audits/official_mode_checks.json')!=linkage['official_categories_hash']:raise ValueError('Official eligibility audit changed')
    source_byid={r['context_id']:r for r in datasets}
    clean=[]
    for split in ['train','validation','test']:
        clean+=read_jsonl(PROJECT/'runs/openai_verified/datasets'/f'{split}.jsonl')
    if len(clean)!=cohort['retained_rows'] or any(digest(r)!=digest(source_byid[r['context_id']]) for r in clean):raise ValueError('Derived labels were altered or lost')
    for label,report in [('openai',results),('openai_verified',principal)]:
        training_rows=read_jsonl(PROJECT/'runs'/label/'datasets/train.jsonl')
        validation_rows=read_jsonl(PROJECT/'runs'/label/'datasets/validation.jsonl')
        for kind,metrics in report['models'].items():
            path=PROJECT/'runs'/label/'models'/kind
            contract=read_json(path/'contract.json')
            if file_hash(path/'model.pt')!=metrics['training']['checkpoint_hash']:raise ValueError('Checkpoint hash mismatch')
            if contract['train']!=digest(training_rows) or contract['validation']!=digest(validation_rows) or contract['source']!=file_hash(PROJECT/'socialb/student.py'):raise ValueError('Model data/code contract mismatch')
    state={'complete':True,'rows':1080,'train':720,'validation':180,'test':180,'models':list(results['models']),
      'label_source':'gpt-6-luna medium frozen LLM simulation','seed':17,'subagents_used':False,
      'previous_version':json.loads(verify.stdout),'cache_entries_verified':len(entries),'zero_new_call_replay':True,
      'tests_passed':True,'api':results['api'],'code_hashes':{str(p.relative_to(PROJECT)):file_hash(p) for p in PROJECT.rglob('*.py') if '__pycache__' not in p.parts}}
    state.update(principal_cohort=cohort,formal_gpu_models=12,principal_models=6,derived_labels_identical_to_source=True)
    write_json(PROJECT/'audits/completion.json',state)
    archive=WORKSPACE/'TogetherPlay_PlanB_Social_2026-11-16.zip'
    if archive.exists():raise FileExistsError('Refusing to replace existing final archive')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(PROJECT.rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or p.suffix in ['.pyc','.tmp','.key','.pem'] or p.name=='.env':continue
            z.write(p,arcname=str(Path(PROJECT.name)/p.relative_to(PROJECT)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise RuntimeError('Archive integrity failed')
    sha=file_hash(archive);write_text(archive.with_suffix('.zip.sha256'),sha+'  '+archive.name+'\n')
    print(json.dumps({'complete':True,'archive':str(archive),'archive_sha256':sha,'generated_rows':1080,'principal_rows':cohort['retained_rows'],'gpu_models':12,'replay_calls':0},ensure_ascii=False))

if __name__=='__main__':main()
