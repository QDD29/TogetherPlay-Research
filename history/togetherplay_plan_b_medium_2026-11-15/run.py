"""Local CLI. Bootstraps the existing CUDA overlay; never installs dependencies."""
from __future__ import annotations
import os
import sys
from pathlib import Path

PROJECT=Path(__file__).resolve().parent
WORKSPACE=PROJECT.parent
sys.dont_write_bytecode=True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for entry in (WORKSPACE/'local_reproduction_results/windows_compat',WORKSPACE/'.togetherplay_work/gpu_torch_overlay'):
    if entry.exists():
        sys.path.insert(0,str(entry))

def main():
    import argparse
    import json
    parser=argparse.ArgumentParser(description='TogetherPlay Plan B active experiments + P-TabM (seed17, CUDA)')
    parser.add_argument('stage',choices=['doctor','prepare','test','run','generate','train','evaluate','replay','verify','recover'])
    parser.add_argument('--provider',default='fixture',choices=['fixture','openai','deepseek','lmstudio'])
    parser.add_argument('--provider-config')
    parser.add_argument('--study',default=str(PROJECT/'configs/study.json'))
    parser.add_argument('--strategy',choices=['active_agent','active_score','random'],default='active_agent')
    parser.add_argument('--allow-generate',action='store_true')
    parser.add_argument('--experiment-id',default='v1')
    parser.add_argument('--recover-call')
    args=parser.parse_args()
    if args.stage=='test':
        import unittest
        tests=unittest.defaultTestLoader.discover(str(PROJECT/'tests'))
        result=unittest.TextTestRunner(verbosity=2).run(tests)
        return 0 if result.wasSuccessful() else 1
    from activeb.common import read_json,archive_source_manifest,verify_original,write_json
    from activeb.data import build_pool,verify_pool
    study=read_json(args.study)
    if study['seed']!=17 or study['training'].get('seed',17)!=17:
        raise ValueError('All experiments use seed17')
    if args.stage=='doctor':
        import torch
        checks={'python':sys.executable,'torch':str(torch.__version__),'cuda_available':torch.cuda.is_available(),
                'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'openai_key_present':bool(os.environ.get('OPENAI_API_KEY')),
                'openai_model':'gpt-6-luna','cloud_request_sent':False,
                'original_present':(WORKSPACE/'togetherplay_plan_b_2026-11-15').is_dir()}
        if checks['cuda_available']:
            a=torch.ones((4,4),device='cuda'); checks['cuda_tensor_check']=float((a@a).sum())==64.
        write_json(PROJECT/'audits/doctor.json',checks)
        print(json.dumps(checks,ensure_ascii=False,indent=2))
        return 0 if checks['cuda_available'] else 1
    if args.stage=='prepare':
        archive_source_manifest(PROJECT)
        result=build_pool(PROJECT,study['data'])
        print(json.dumps({k:result[k] for k in ('contexts','blocks','markets','split_counts','passed')},ensure_ascii=False,indent=2))
        return 0
    if args.stage=='verify':
        print(json.dumps({'original':verify_original(PROJECT),'data':verify_pool(PROJECT)},ensure_ascii=False,indent=2))
        return 0
    from activeb.pipeline import execute
    filename=args.provider_config or PROJECT/'configs'/f'{args.provider}.json'
    if not args.provider_config and not Path(filename).exists():
        filename=PROJECT/'configs'/f'{args.provider}.example.json'
    provider=read_json(filename)
    if provider['provider']!=args.provider:
        raise ValueError('Provider config mismatch')
    if args.stage=='recover':
        if not args.allow_generate or not args.recover_call:raise ValueError('Explicit recovery requires --allow-generate and --recover-call')
        from activeb.recovery import recover_call
        cache=PROJECT/'cache'/args.provider
        if args.experiment_id!='v1':cache=cache/args.experiment_id
        result=recover_call({**provider,'cache_only':False,'allow_generate':True,'allow_cloud':True},cache,args.recover_call)
        print(json.dumps(result,indent=2))
        return 0
    result=execute(PROJECT,study,provider,args.stage,args.strategy,args.allow_generate,args.experiment_id)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 0

if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError,FileNotFoundError,FileExistsError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        raise SystemExit(2)
