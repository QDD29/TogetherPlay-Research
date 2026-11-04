from pathlib import Path
import json,subprocess,sys,os,hashlib,time
R=Path(__file__).resolve().parents[1];p=json.loads((R/'configs/protocol.json').read_text());t=time.time()
codehash=hashlib.sha256((R/'src/experiment.py').read_bytes()).hexdigest()
(R/'results/code_frozen_before_batch.json').write_text(json.dumps({'code_sha256':codehash,'protocol_sha256':hashlib.sha256((R/'configs/protocol.json').read_bytes()).hexdigest(),'prior_pilot':'heterogeneous seed17, code readiness only; asymmetry formula corrected before its first run; float32 algebra verification tolerance corrected before full runs'},indent=2))
for world in p['worlds']:
 for seed in p['seeds']:
  out=R/'results'/f'{world}_s{seed}';out.mkdir(exist_ok=True)
  with (out/'run.log').open('w') as log:
   c=subprocess.run([sys.executable,str(R/'src/experiment.py'),'--seed',str(seed),'--world',world],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2'))
  print(world,seed,'return',c.returncode,flush=True)
  if c.returncode:raise RuntimeError((out/'run.log').read_text())
(R/'results/batch_complete.json').write_text(json.dumps({'wall_seconds':time.time()-t,'runs':len(p['worlds'])*len(p['seeds']),'code_unchanged':codehash==hashlib.sha256((R/'src/experiment.py').read_bytes()).hexdigest()},indent=2))
