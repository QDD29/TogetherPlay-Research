import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse,time,json
import numpy as np,scipy.sparse as sp,torch
from common import *
from generators import DMCIRGenerator

def inputs(mode,split,teacher):
    cw=np.load(ROOT/'data/warm_content.npy');c=np.load(ROOT/f'data/{split}_content.npy');ref=np.load(ROOT/f'data/{split}_reference.npy');rv=teacher['item'][ref]
    cond=c if mode=='dm_content' else np.concatenate([c,c-cw[ref],rv],1)
    target=teacher['item'].copy() if split=='warm' else None
    if split=='warm' and mode=='dm_reference_residual':target=(target-rv)/2
    return torch.from_numpy(cond.astype(np.float32)), None if target is None else torch.from_numpy(target),rv

def make_model(cd,cfg):return DMCIRGenerator(cd,cfg['dim'],cfg['hidden'][0],cfg['experts'],cfg['condition_hidden'],cfg['steps'],cfg['beta_start'],cfg['beta_end'])

@torch.inference_mode()
def predict(m,mode,c,rv,seed):
    result=m.generate(c,seed).numpy()
    return rv+2*result if mode=='dm_reference_residual' else result

def train(tag,mode):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    td=ROOT/'results/teachers'/tag;tc=json.loads((td/'finished.json').read_text());seed=tc['seed'];torch.manual_seed(seed)
    teacher=dict(np.load(td/'embeddings.npz'));cfg=json.loads((ROOT/'provenance/generator_config.json').read_text())
    out=ROOT/'results/transfers'/f'{tag}__{mode}';out.mkdir(parents=True,exist_ok=True)
    if (out/'finished.json').exists():return
    with Meter() as meter:
        c,target,_=inputs(mode,'warm',teacher);cv,_,rv=inputs(mode,'val',teacher)
        truth=sp.load_npz(ROOT/'data/val_interactions.npz').tocsr();users=np.load(ROOT/'data/val_users.npy')
        m=make_model(c.shape[1],cfg);opt=torch.optim.Adam(m.parameters(),lr=cfg['lr']);best=-1;logs=[];learn_time=0.;valtime=0.
        for ep in range(1,cfg['epochs']+1):
            tic=time.perf_counter();m.train();order=torch.randperm(len(c));losses=[]
            for st in range(0,len(c),cfg['batch_size']):
                idx=order[st:st+cfg['batch_size']];opt.zero_grad(set_to_none=True);loss,raw=m.objective(target[idx],c[idx],cfg['conditional_keep_probability'],cfg['weight_reg'])
                assert torch.isfinite(loss);loss.backward();opt.step();losses.append(float(raw.detach()))
            learn_time+=time.perf_counter()-tic;rec={'epoch':ep,'L1':float(np.mean(losses))}
            if ep%cfg['validate_every']==0:
                start=time.perf_counter();vec=predict(m,mode,cv,rv,seed+1000);stat=evaluate_vectors(teacher['user'],vec,truth,users);valtime+=time.perf_counter()-start;rec.update(stat)
                if stat['ndcg20']>best:
                    best=stat['ndcg20'];bestep=ep;torch.save({'state':m.state_dict(),'mode':mode,'seed':seed,'tag':tag,'condition_dim':c.shape[1],'cfg':cfg,'epoch':ep,'protocol_sha256':sha(ROOT/'protocol.json'),'teacher_embedding_sha256':sha(td/'embeddings.npz')},out/'checkpoint.pt')
                    np.save(out/'val_vectors.npy',vec);evaluate_vectors(teacher['user'],vec,truth,users,save=out/'val_metrics.npz');beststat=stat
                print(json.dumps({'run':tag,'method':mode,**rec}),flush=True)
            logs.append(rec)
        record={'tag':tag,'kind':tc['kind'],'seed':seed,'mode':mode,'best_epoch':bestep,'validation':beststat,'log':logs,'learning_seconds':learn_time,'validation_seconds':valtime,'n_parameters':sum(p.numel() for p in m.parameters()),'config':cfg,'protocol_sha256':sha(ROOT/'protocol.json')}
    record['resources']=meter.result;dump(out/'finished.json',record)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--mode',required=True);a=ap.parse_args();train(a.tag,a.mode)
