"""Train, compare and replay invitation scorers on cached one-round observations."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

from single_round import ROOT, OUT, cohort, PLAY_TYPES
for entry in ['local_reproduction_results/windows_compat','.togetherplay_work/gpu_torch_overlay']:
    sys.path.insert(0,str(ROOT.parent/entry))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from activeb.common import read_jsonl,write_json,write_jsonl

KINDS = ('mlp','tabm','evidence','sum','independent')
MODES = ['single-player session','multiplayer session','cooperative','competitive','explore','build','collect','combat']


def features(c, mode, embeddings=None):
    if embeddings is None:
        u,v,g = [np.asarray(c['embeddings'][r],np.float32) for r in ('u','v','g')]
    else:
        u,g = embeddings['users'][c['u']],embeddings['games'][c['g']]
        v = embeddings['users'][max(0,c['v'])]
    joint = c['v']>=0
    if not joint:
        v = np.zeros_like(u)
    modes = np.array([m==PLAY_TYPES.get(mode,mode) for m in MODES],np.float32)
    return [np.r_[u,g,u@g], np.r_[v,v@g,joint], np.r_[u*v,abs(u-v)*joint],
            np.r_[modes,modes*(u@g),modes*(v@g)]]


class Scorer(nn.Module):
    def __init__(self, widths, kind, hidden=48, dropout=0.):
        super().__init__()
        self.kind, self.widths = kind,widths
        d,h = sum(widths),hidden
        self.dropout=nn.Dropout(dropout)
        if kind=='independent':
            self.members=nn.ModuleList([nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,2)) for _ in widths])
            return
        self.base=nn.Linear(d,h)
        self.head=nn.Linear(h,2)
        if kind not in ('mlp','sum_unmodulated'):
            sizes=[d]*4 if kind=='tabm' else widths
            self.r=nn.ParameterList([nn.Parameter(torch.ones(w)+torch.randn(w)*.05) for w in sizes])
            self.s=nn.Parameter(torch.randn(4,h)*.1+1)

    def forward(self,x,joint):
        if self.kind=='independent':
            return torch.stack([m(x) for m in self.members],1).sigmoid()
        base=self.base(x).relu()
        if self.kind=='mlp':
            return self.head(self.dropout(base))[:,None,:].sigmoid()
        if self.kind=='tabm':
            hidden=[F.linear(x*r,self.base.weight,self.base.bias).relu()*s for r,s in zip(self.r,self.s)]
        else:
            blocks=x.split(self.widths,dim=1)
            weights=self.base.weight.split(self.widths,dim=1)
            if self.kind=='sum_unmodulated':
                corrections=[F.linear(block,w).relu() for block,w in zip(blocks,weights)]
            else:
                corrections=[F.linear(block*r,w).relu()*s for block,w,r,s in zip(blocks,weights,self.r,self.s)]
            corrections=[v*joint if k in (1,2) else v for k,v in enumerate(corrections)]
            hidden=[base+sum(corrections)] if self.kind in ('sum','sum_unmodulated') else [base+v for v in corrections]
        return self.head(self.dropout(torch.stack(hidden,1))).sigmoid()


def score(out):
    return out.prod(dim=-1).mean(dim=1)


def regret(rows,scores):
    groups=defaultdict(lambda:defaultdict(list))
    for r,p in zip(rows,scores):
        groups[r['block_id']][r['context_id'],r['mode']].append((p,r['experience']))
    losses=[]
    for group in groups.values():
        values=np.array([np.mean(v,axis=0) for v in group.values()])
        losses.append(values[:,1].max()-values[values[:,0].argmax(),1])
    return float(np.mean(losses))


def experiment(folder,embed_path=None,ablate_modulation=False,context_rows=None,kinds=None):
    obs=read_jsonl(folder/'observations.jsonl')
    contexts={c['context_id']:c for c in (cohort() if context_rows is None else context_rows)}
    if set(contexts)!={r['context_id'] for r in obs}:
        raise ValueError('Expected complete verified cohort')
    embeddings=None
    if embed_path:
        with np.load(embed_path) as archive:
            embeddings={name:archive[name] for name in ('users','games')}
    blocks=[features(contexts[r['context_id']],r['mode'],embeddings) for r in obs]
    widths=[len(v) for v in blocks[0]]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(1)
    raw=torch.tensor(np.asarray([np.concatenate(b) for b in blocks]),dtype=torch.float32,device=device)
    train=np.array([r['split']=='train' for r in obs])
    mean,std=raw[train].mean(0),raw[train].std(0).clamp_min(1e-5)
    x=(raw-mean)/std
    joint=torch.tensor([[contexts[r['context_id']]['v']>=0] for r in obs],device=device)
    target=torch.tensor([[r['joined'],r['satisfaction']] for r in obs],device=device)
    masks={s:np.array([r['split']==s for r in obs]) for s in ('train','validation','test')}
    val=masks['validation']
    test=masks['test']
    rows=[r for r,m in zip(obs,test) if m]
    path=folder/(Path(embed_path).stem if embed_path else 'lightgcn')
    path.mkdir(exist_ok=True)
    results={}
    def sync():
        if device=='cuda':
            torch.cuda.synchronize()
    for kind in (kinds or (('sum_unmodulated',) if ablate_modulation else KINDS)):
        torch.manual_seed(17)
        model=Scorer(widths,kind).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
        best=float('inf')
        if device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        sync()
        start=time.perf_counter()
        for epoch in range(180):
            model.train()
            out=model(x[train],joint[train])
            y=target[train]
            loss=F.binary_cross_entropy(out[:,:,0],y[:,0,None].expand_as(out[:,:,0]))
            mask=y[:,0].bool()
            if mask.any():
                loss=loss+(out[mask,:,1]-y[mask,1,None]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                pred=score(model(x[val],joint[val]))
                metric=(pred-target[val].prod(1)).square().mean().item()
            if metric<best:
                best,best_epoch=metric,epoch
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            elif epoch-best_epoch>=20:
                break
        sync()
        train_seconds=time.perf_counter()-start
        model.load_state_dict(state)
        model.eval()
        torch.save(dict(model=state,mean=mean.cpu(),std=std.cpu(),kind=kind,widths=widths),path/f'{kind}.pt')
        with torch.no_grad():
            tx,tj=x[test],joint[test]
            for _ in range(8):
                model(tx,tj)
            sync()
            start=time.perf_counter()
            for _ in range(100):
                out=model(tx,tj)
            sync()
            throughput=100*len(tx)/(time.perf_counter()-start)
            p=out[:,:,0].mean(1)
            scores=score(out).cpu().numpy()
            results[kind]=dict(parameters=sum(p.numel() for p in model.parameters()),device=device,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                best_epoch=best_epoch,validation_mse=best,train_seconds=train_seconds,rows_per_second=throughput,
                regret=regret(rows,scores),brier=float((p-target[test,0]).square().mean()))
            results[kind]['validation_regret']=regret([r for r,m in zip(obs,val) if m],
                score(model(x[val],joint[val])).cpu().numpy())
            positive=target[test,0].bool()
            conditional=score(out)/p.clamp_min(1e-8)
            results[kind]['conditional_satisfaction_rmse']=float(
                (conditional[positive]-target[test,1][positive]).square().mean().sqrt()) if positive.any() else None
            predictions=[dict(context_id=r['context_id'],mode=r['mode'],repeat=r['repeat'],score=float(s),
                              participation=float(prob),block_id=r['block_id']) for r,s,prob in zip(rows,scores,p.tolist())]
            write_jsonl(path/f'{kind}_predictions.jsonl',predictions)
            top=defaultdict(dict)
            for item in predictions:
                c=contexts[item['context_id']]
                prev=top[c['u']].get(c['g'])
                if prev is None or item['score']>prev['score']:
                    top[c['u']][c['g']]=dict(game=c['game']['name'],condition=c['condition'],friend=c['v'],
                                               mode=item['mode'],score=item['score'])
            write_json(path/f'{kind}_recommendations.json',{str(u):sorted(items.values(),key=lambda a:-a['score'])
                                                          for u,items in top.items()})
    write_json(path/('modulation_ablation.json' if ablate_modulation else 'results.json'),results)
    print(path, device, len(obs),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixture',action='store_true')
    parser.add_argument('--embeddings')
    parser.add_argument('--ablate-modulation',action='store_true')
    args=parser.parse_args()
    experiment(OUT/('fixture' if args.fixture else 'openai'),args.embeddings,args.ablate_modulation)
