"""Create a clean, self-contained training directory without touching archived results."""
from pathlib import Path
import argparse,shutil,json
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--dest',required=True);a=p.parse_args();dest=Path(a.dest).expanduser().resolve()
if dest.exists():raise SystemExit('Destination already exists. Choose a new directory; no files were changed.')
dest.mkdir(parents=True)
for directory in ['src','data','provenance']:
 shutil.copytree(ROOT/directory,dest/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for filename in ['protocol.json','protocol_mixed_diagnostic.json','LICENSE_GPL3.txt','requirements.txt','README_zh.md']:
 shutil.copy2(ROOT/filename,dest/filename)
for directory in ['results/logs','results/selections','figures']:(dest/directory).mkdir(parents=True)
(dest/'results/external_training_jobs.json').write_text('[]')
print('Created:',dest)
print('Run in the new directory: python src/run_scheduler.py && python src/evaluate_study.py && python src/evaluate_mixed.py && python src/analyze_study.py && python src/verify_study.py')
