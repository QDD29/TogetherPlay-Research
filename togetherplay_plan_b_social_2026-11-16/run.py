import os,sys,json
os.environ.setdefault('PYTHONUTF8','1')
sys.stdout.reconfigure(encoding='utf-8');sys.stderr.reconfigure(encoding='utf-8')
from pathlib import Path
PROJECT=Path(__file__).resolve().parent;WORKSPACE=PROJECT.parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');sys.dont_write_bytecode=True
for entry in [WORKSPACE/'local_reproduction_results/windows_compat',WORKSPACE/'.togetherplay_work/gpu_torch_overlay']:
    sys.path.insert(0,str(entry))

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['doctor','prepare','test','generate','train','evaluate','run','replay','verify','recover','qualify'])
    parser.add_argument('--provider',default='fixture');parser.add_argument('--allow-generate',action='store_true')
    parser.add_argument('--limit',type=int);parser.add_argument('--recover-call')
    parser.add_argument('--offset',type=int,default=0)
    args=parser.parse_args()
    from activeb.common import file_hash,write_json,read_json
    if args.stage=='doctor':
        import torch
        result={'cuda':torch.cuda.is_available(),'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'key_present':bool(os.environ.get('OPENAI_API_KEY'))}
        print(json.dumps(result));return 0 if result['cuda'] else 1
    if args.stage=='test':
        import unittest
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(PROJECT/'tests')))
        return 0 if result.wasSuccessful() else 1
    from socialb.data import prepare,verify
    if args.stage=='prepare':
        previous=WORKSPACE/'togetherplay_plan_b_medium_2026-11-15'
        manifest={'source':str(previous),'files':{str(p.relative_to(previous)):file_hash(p) for p in previous.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.tmp'},
          'archive_sha256':file_hash(WORKSPACE/'TogetherPlay_PlanB_Luna_Medium_2026-11-15.zip')}
        write_json(PROJECT/'audits/previous_version.json',manifest,True)
        result=prepare(PROJECT);print(json.dumps({k:result[k] for k in ['blocks','contexts','split_counts','source_users','join_equals_set_intersection']},ensure_ascii=False));return 0
    if args.stage=='verify':
        verify(PROJECT);m=read_json(PROJECT/'audits/previous_version.json')
        for name,sha in m['files'].items():
            if file_hash(Path(m['source'])/name)!=sha:raise ValueError('Previous version changed: '+name)
        if file_hash(WORKSPACE/'TogetherPlay_PlanB_Luna_Medium_2026-11-15.zip')!=m['archive_sha256']:raise ValueError('Old archive changed')
        from activeb.common import verify_original
        original=verify_original(Path(m['source']))
        print(json.dumps({'data_unchanged':True,'previous_version_unchanged':True,'verified_previous_files':len(m['files']),'original_plan_b':original}));return 0
    from socialb.pipeline import generate,train,evaluate,config
    if args.stage=='qualify':
        from socialb.qualification import build
        result=build(PROJECT,args.provider)
    elif args.stage=='recover':
        if not args.allow_generate or not args.recover_call:raise ValueError('Explicit recovery arguments required')
        from activeb.recovery import recover_call
        result=recover_call(config(PROJECT,args.provider,True),PROJECT/'cache'/args.provider,args.recover_call)
    elif args.stage=='generate':result=generate(PROJECT,args.provider,args.allow_generate,args.limit,offset=args.offset)
    elif args.stage=='replay':result=generate(PROJECT,args.provider,replay=True)
    elif args.stage=='train':result=train(PROJECT,args.provider)
    elif args.stage=='evaluate':
        result=evaluate(PROJECT,args.provider)
        from socialb.diagnostics import run as diagnose
        result['diagnostics']=diagnose(PROJECT,args.provider)
    else:
        print(json.dumps({'stage':'generation_completed',**generate(PROJECT,args.provider,args.allow_generate)}),flush=True)
        train(PROJECT,args.provider);result=evaluate(PROJECT,args.provider)
        from socialb.diagnostics import run as diagnose
        result['diagnostics']=diagnose(PROJECT,args.provider)
    print(json.dumps(result,ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
