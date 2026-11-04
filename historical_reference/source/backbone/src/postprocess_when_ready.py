from pathlib import Path
import subprocess,sys,time,json,os
root=Path(__file__).resolve().parents[1]
while not (root/'results/all_training_complete.json').exists():time.sleep(5)
cmds=[['src/evaluate_study.py'],['src/evaluate_mixed.py'],['src/analyze_study.py'],['src/verify_study.py']]
cmds += [['src/benchmark_costs.py','--kind',k] for k in ['mf','lightgcn','xsimgcl','dimcl']]
cmds += [['src/portable_replay.py']]
for i,cmd in enumerate(cmds):
 print('POST',cmd,flush=True)
 with open(root/f'results/post_{i:02d}_{Path(cmd[0]).stem}.log','w') as f:r=subprocess.run([sys.executable,*cmd],stdout=f,stderr=subprocess.STDOUT,cwd=root)
 if r.returncode:raise RuntimeError(f'Postprocessing failed: {cmd}')
(root/'results/all_computation_complete.json').write_text(json.dumps({'done':True,'time':time.time()}));print('ALL_COMPUTATION_COMPLETE',flush=True)
