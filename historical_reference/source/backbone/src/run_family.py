# Historical setup helper retained for provenance. Use run_scheduler.py and benchmark_costs.py for the final study.
import subprocess,sys,json,time
from pathlib import Path
from common import ROOT,dump,sha

def command(args,log):
    with open(log,'w') as f:
        r=subprocess.run([sys.executable,*args],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
    if r.returncode:raise RuntimeError(f'{args} failed; {log}')

def family(kind):
    logs=ROOT/'results/logs';logs.mkdir(exist_ok=True)
    for ci in [0,1]:
        tag=f'{kind}_s17_c{ci}';command(['src/train_backbone.py','--kind',kind,'--seed','17','--config',str(ci)],logs/(tag+'.log'))
    choices=[json.loads((ROOT/f'results/teachers/{kind}_s17_c{c}/finished.json').read_text()) for c in [0,1]]
    winner=max(choices,key=lambda r:r['best_warm_val_ndcg20']);ci=winner['config_index']
    dump(ROOT/f'results/selections/{kind}.json',{'kind':kind,'criterion':'seed17 warm-validation NDCG20','selected_config':ci,'pilot_val_scores':{str(c['config_index']):c['best_warm_val_ndcg20'] for c in choices},'protocol_sha256':sha(ROOT/'protocol.json'),'time':time.time()})
    print('SELECTED',kind,ci,flush=True)
    for seed in [17,29,43]:
        tag=f'{kind}_s{seed}_c{ci}'
        if seed!=17:command(['src/train_backbone.py','--kind',kind,'--seed',str(seed),'--config',str(ci),'--stage','main'],logs/(tag+'.log'))
        for mode in ['dm_content','dm_retrieval_direct','dm_reference_residual']:
            command(['src/train_transfer.py','--tag',tag,'--mode',mode],logs/(tag+'__'+mode+'.log'))
    dump(ROOT/f'results/{kind}_complete.json',{'done':True,'time':time.time()});print('FAMILY_COMPLETE',kind,flush=True)

if __name__=='__main__':
    for kind in sys.argv[1:]:family(kind)
