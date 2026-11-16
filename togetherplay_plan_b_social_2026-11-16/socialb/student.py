"""Compact TabM-style BatchEnsemble with rank-8 friend-conditioned item editing.

Independent implementation, not the official TabM package. Same two supervision
heads for concat/FiLM/editor ablations; solo masks are enforced after normalization.
"""
import time,random
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from activeb.student import BatchEnsembleLinear
from activeb.common import digest,file_hash,read_json,write_json

KINDS=['mlp','concat_tabm','ptabm_film','friend_editor','editor_no_pair','editor_no_friend']

def seed():
    random.seed(17);np.random.seed(17);torch.manual_seed(17);torch.cuda.manual_seed_all(17)
    torch.use_deterministic_algorithms(True)

def tensors(rows,xkeys,zkeys,device='cuda'):
    for r in rows:
        if set(r['X_pre'])!=set(xkeys) or any(set(r['Z_pre'][p])!=set(zkeys) for p in ['u','v']):raise ValueError('Feature schema differs')
    return [torch.tensor(v,dtype=torch.float32,device=device) for v in (
        [[r['X_pre'][k] for k in xkeys] for r in rows],
        [[[r['Z_pre'][p][k] for k in zkeys] for p in ['u','v']] for r in rows],
        [r['condition']!='solo' for r in rows], [r['y'] for r in rows], [r['participation'] for r in rows])]

def pair_indices(rows,device):
    groups=defaultdict(dict)
    for i,r in enumerate(rows):groups[r['block_id']][r['condition']]=i
    pairs=[]
    for group in groups.values():
        if set(group)!={'solo','friend_a','friend_b'}:raise ValueError('Incomplete paired supervision block')
        pairs.extend((group[a],group[b]) for a,b in [('friend_a','solo'),('friend_b','solo'),('friend_a','friend_b')])
    return torch.tensor(pairs,device=device)

class Student(nn.Module):
    def __init__(self,kind,xkeys,zkeys,width=48,branches=8):
        super().__init__();self.kind=kind;self.xkeys=xkeys;self.zkeys=zkeys
        self.k=1 if kind=='mlp' else branches;dx=len(xkeys);dz=len(zkeys)
        for name,dim in [('xm',dx),('xs',dx),('zm',dz),('zs',dz)]:self.register_buffer(name,torch.ones(dim) if name.endswith('s') else torch.zeros(dim))
        self.gidx=[i for i,k in enumerate(xkeys) if k.startswith('game_embedding_')]
        self.editor=kind in ['friend_editor','editor_no_pair','editor_no_friend']
        if self.editor:
            self.edit_down=nn.Linear(dx+2*dz,8)
            self.edit_up=nn.Linear(8,len(self.gidx),bias=False)
            nn.init.normal_(self.edit_up.weight,std=.01)
        self.film=nn.Linear(2*dz,2*width) if kind=='ptabm_film' else None
        input_dim=dx+dz if self.editor or self.film is not None else dx+2*dz
        self.first=BatchEnsembleLinear(input_dim,width,self.k,diverse=True)
        self.second=BatchEnsembleLinear(width,width,self.k)
        self.reward=nn.Linear(width,1);self.participation=nn.Linear(width,1)

    def forward(self,x,z,social,return_delta=False):
        x=(x-self.xm)/self.xs;z=(z-self.zm)/self.zs
        zu=z[:,0];zv=z[:,1]*social[:,None]
        if self.kind=='editor_no_friend':zv=zv*0
        delta=torch.zeros((len(x),len(self.gidx)),device=x.device)
        if self.editor:
            gate=social if self.kind!='editor_no_friend' else social*0
            delta=.5*torch.tanh(self.edit_up(torch.tanh(self.edit_down(torch.cat([x,zu,zv],1)))))*gate[:,None]
            edited=x.clone();edited[:,self.gidx]=edited[:,self.gidx]+delta
            h=torch.cat([edited,zu],1)
        elif self.film is not None:h=torch.cat([x,zu],1)
        else:h=torch.cat([x,zu,zv],1)
        h=self.first(h[:,None,:].expand(-1,self.k,-1))
        if self.film is not None:
            scale,bias=self.film(torch.cat([zu,zv],1)).chunk(2,1)
            h=h*(1+.1*torch.tanh(scale[:,None]))+.1*bias[:,None]
        h=torch.relu(self.second(torch.relu(h)))
        out=(self.reward(h).squeeze(-1),self.participation(h).squeeze(-1))
        return (*out,delta) if return_delta else out

def objective(model,t,pairs,paired):
    x,z,s,y,p=t;yr,pr=model(x,z,s)
    loss=((yr-y[:,None])**2).mean()+.15*nn.functional.binary_cross_entropy_with_logits(pr,p[:,None].expand_as(pr))
    if paired:
        a,b=pairs.T
        loss=loss+.3*((yr[a]-yr[b]-(y[a]-y[b])[:,None])**2).mean()
        loss=loss+.05*((pr[a].sigmoid()-pr[b].sigmoid()-(p[a]-p[b])[:,None])**2).mean()
    return loss

def fit(project,provider,kind,train,val,epochs=500):
    if not torch.cuda.is_available():raise RuntimeError('Formal fitting requires CUDA')
    if {r['u'] for r in train}&{r['u'] for r in val}:raise ValueError('Focal-user leakage')
    path=project/'runs'/provider/'models'/kind;path.mkdir(parents=True,exist_ok=True)
    config={'seed':17,'kind':kind,'width':48,'branches':8,'editor_rank':8,'epochs':epochs,'patience':60,'lr':.001,'weight_decay':.0001,'paired':kind=='friend_editor'}
    contract={'config':config,'train':digest(train),'validation':digest(val),'source':file_hash(__file__)}
    write_json(path/'contract.json',contract,True)
    if (path/'complete.json').exists():
        meta=read_json(path/'complete.json')
        if file_hash(path/'model.pt')!=meta['checkpoint_hash']:raise ValueError('Checkpoint changed')
        return load(path/'model.pt'),meta
    seed();torch.set_num_threads(4)
    xkeys=sorted(train[0]['X_pre']);zkeys=sorted(train[0]['Z_pre']['u'])
    model=Student(kind,xkeys,zkeys).cuda();tt=tensors(train,xkeys,zkeys);vt=tensors(val,xkeys,zkeys)
    with torch.no_grad():
        model.xm.copy_(tt[0].mean(0));model.xs.copy_(tt[0].std(0).clamp_min(.05))
        players=torch.cat([tt[1][:,0],tt[1][tt[2].bool(),1]],0)
        model.zm.copy_(players.mean(0));model.zs.copy_(players.std(0).clamp_min(.05))
    tp=pair_indices(train,'cuda');vp=pair_indices(val,'cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf');best_epoch=0;history=[];started=time.perf_counter()
    for epoch in range(epochs):
        model.train();opt.zero_grad();loss=objective(model,tt,tp,config['paired']);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():vl=float(objective(model,vt,vp,config['paired']))
        history.append({'epoch':epoch+1,'train_objective':float(loss.detach()),'validation_objective':vl})
        if vl<best-1e-7:
            best=vl;best_epoch=epoch+1
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch+1-best_epoch>=60:break
    model.load_state_dict(best_state);torch.cuda.synchronize()
    torch.save({'kind':kind,'xkeys':xkeys,'zkeys':zkeys,'state':best_state},path/'model.pt')
    meta={'config':config,'parameters':sum(p.numel() for p in model.parameters()),'best_epoch':best_epoch,'epochs_run':len(history),
      'training_seconds':time.perf_counter()-started,'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),
      'best_validation_objective':best,'checkpoint_hash':file_hash(path/'model.pt')}
    write_json(path/'history.json',history,True);write_json(path/'complete.json',meta,True)
    return model,meta

def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=Student(ck['kind'],ck['xkeys'],ck['zkeys']).cuda();model.load_state_dict(ck['state']);model.eval();return model

def predict(model,rows):
    if next(model.parameters()).device.type!='cuda':raise RuntimeError('Formal inference requires CUDA')
    t=tensors(rows,model.xkeys,model.zkeys)
    torch.cuda.synchronize();started=time.perf_counter()
    with torch.no_grad():yr,pr,delta=model(*t[:3],return_delta=True)
    torch.cuda.synchronize();seconds=time.perf_counter()-started
    return yr.mean(1).cpu().tolist(),pr.sigmoid().mean(1).cpu().tolist(),delta.norm(dim=1).cpu().tolist(),seconds
