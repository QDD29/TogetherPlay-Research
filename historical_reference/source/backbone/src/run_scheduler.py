"""Two-worker in-turn scheduler; selects only using validation, never opens test."""
import subprocess,sys,json,time,os,psutil
from common import ROOT,dump,sha
kinds=['dimcl','xsimgcl','lightgcn','mf'];seeds=[17,29,43];modes=['dm_content','dm_retrieval_direct','dm_reference_residual']
protocol=json.loads((ROOT/'protocol.json').read_text());logs=ROOT/'results/logs';active=[]
for e in json.loads((ROOT/'results/external_training_jobs.json').read_text()):active.append({'external':e,'key':'external_'+str(e['pid'])})
def is_finished(task):return task['marker'].exists()
def alive(t):
 if 'proc' in t:return t['proc'].poll() is None
 e=t['external']
 try:p=psutil.Process(e['pid']);return abs(p.create_time()-e['create_time'])<.1 and p.status()!=psutil.STATUS_ZOMBIE
 except psutil.NoSuchProcess:return False

def teacher_task(k,s,c):
 tag=f'{k}_s{s}_c{c}';return {'key':tag,'marker':ROOT/f'results/teachers/{tag}/finished.json','cmd':['src/train_backbone.py','--kind',k,'--seed',str(s),'--config',str(c),'--stage','pilot' if s==17 else 'main'],'type':'teacher','kind':k}

def get_tasks():
 tasks=[];selected={}
 for k in kinds:
  pilots=[teacher_task(k,17,c) for c in range(len(protocol['pilot_configs'][k]))];tasks.extend(t for t in pilots if not is_finished(t))
  if not all(is_finished(t) for t in pilots):continue
  ch=[json.loads(t['marker'].read_text()) for t in pilots];winner=max(ch,key=lambda r:r['best_warm_val_ndcg20']);ci=winner['config_index'];selected[k]=ci
  path=ROOT/f'results/selections/{k}.json';record={'kind':k,'criterion':'seed17 warm-validation NDCG20','selected_config':ci,'pilot_val_scores':{str(r['config_index']):r['best_warm_val_ndcg20'] for r in ch},'protocol_sha256':sha(ROOT/'protocol.json')}
  if not path.exists() or json.loads(path.read_text()).get('selected_config')!=ci:dump(path,record);print('SELECTED',k,ci,record['pilot_val_scores'],flush=True)
  for s in seeds:
   t=teacher_task(k,s,ci)
   if not is_finished(t):tasks.append(t);continue
   tag=t['key']
   for m in modes:
    tr={'key':tag+'__'+m,'marker':ROOT/f'results/transfers/{tag}__{m}/finished.json','cmd':['src/train_transfer.py','--tag',tag,'--mode',m],'type':'transfer','kind':k}
    if not is_finished(tr):tasks.append(tr)
  if all((ROOT/f'results/transfers/{k}_s{s}_c{ci}__{m}/finished.json').exists() for s in seeds for m in modes):dump(ROOT/f'results/{k}_complete.json',{'done':True,'selected_config':ci})
 tasks.sort(key=lambda t:(0 if t['type']=='teacher' else 1,kinds.index(t['kind']),t['key']))
 return tasks,selected

while True:
 for t in list(active):
  if alive(t):continue
  if 'proc' in t and t['proc'].returncode!=0:raise RuntimeError(f"Run failed: {t['key']}, inspect log")
  active.remove(t)
 tasks,selected=get_tasks();running={t['key'] for t in active}
 # Existing external workers claim their teacher tag until process exits.
 for t in active:
  if 'external' in t:
   c=t['external']['cmd']
   if '--kind' in c:running.add(c[c.index('--kind')+1]+'_s'+c[c.index('--seed')+1]+'_c'+c[c.index('--config')+1])
 for t in tasks:
  if len(active)>=2:break
  if t['key'] in running:continue
  f=open(logs/(t['key']+'.log'),'a');env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
  proc=subprocess.Popen([sys.executable,*t['cmd']],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env);f.close();active.append({**t,'proc':proc});running.add(t['key']);print('START',t['key'],proc.pid,flush=True)
 dump(ROOT/'results/scheduler_status.json',{'time':time.time(),'running':[t['key'] for t in active],'pending':len(tasks),'selected':selected})
 if not tasks and not active and len(selected)==4:break
 time.sleep(2)
dump(ROOT/'results/all_training_complete.json',{'done':True,'time':time.time(),'protocol_sha256':sha(ROOT/'protocol.json')});print('ALL_TRAINING_COMPLETE',flush=True)
