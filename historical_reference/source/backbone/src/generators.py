"""DMCIR-inspired generator port. See provenance for adaptations and license.
MoE guide + clean-x0 denoiser, dual L1 objective, conditional dropout, ancestral DDPM.
The optional residual target and reference condition are this experiment's candidate.
"""
import torch
from torch import nn

class DMCIRGenerator(nn.Module):
    def __init__(self,cond_dim,dim=64,hidden=128,n_experts=5,cond_hidden=64,steps=200,beta_start=.0001,beta_end=.05):
        super().__init__();self.dim=dim;self.steps=steps;self.n_experts=n_experts
        self.cond=nn.Linear(cond_dim,cond_hidden);self.gate=nn.Linear(cond_hidden,n_experts)
        self.experts=nn.ModuleList([nn.Linear(cond_hidden,dim) for _ in range(n_experts)])
        self.time=nn.Sequential(nn.Linear(4,4),nn.SiLU(),nn.Linear(4,4))
        self.net=nn.Sequential(nn.Linear(dim+4+dim+cond_hidden,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,dim))
        for layer in self.modules():
            if isinstance(layer,nn.Linear):nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
        beta=torch.cat([torch.zeros(1),beta_start+torch.arange(steps)*(beta_end-beta_start)/steps])
        alpha=1-beta;abar=torch.cumprod(alpha,dim=0)
        self.register_buffer('beta',beta);self.register_buffer('alpha',alpha);self.register_buffer('abar',abar)
    def forward(self,x,t,condition,keep=None):
        c=self.cond(condition)
        if keep is not None:c=c*keep[:,None]
        gates=self.gate(c).tanh();experts=torch.stack([e(c) for e in self.experts],1)
        guide=(gates[:,:,None]*experts).sum(1).tanh()
        freq=torch.tensor([1.,1e-4],device=x.device);angles=t[:,None]*freq[None,:]
        temb=self.time(torch.cat([angles.sin(),angles.cos()],-1))
        clean=self.net(torch.cat([x,temb,guide,c],1));return guide,clean
    def objective(self,x0,c,keep_probability=.8,reg=.0001):
        t=torch.randint(1,self.steps+1,(len(x0),),device=x0.device)
        a=self.abar[t,None];xt=a.sqrt()*x0+(1-a).sqrt()*torch.randn_like(x0)
        keep=(torch.rand(len(x0),device=x0.device)<keep_probability).float()
        guide,pred=self(xt,t.float(),c,keep)
        loss=(guide-x0).abs().mean()+(pred-x0).abs().mean()
        layers=[self.cond,self.gate,*self.experts,*[l for l in self.net if isinstance(l,nn.Linear)]]
        penalty=sum(layer.weight.square().sum() for layer in layers)
        return loss+reg*penalty,loss
    @torch.inference_mode()
    def generate(self,conditions,seed=1017,batch_size=256):
        self.eval();device=next(self.parameters()).device
        gen=torch.Generator(device=device).manual_seed(seed);out=[]
        for s in range(0,len(conditions),batch_size):
            c=conditions[s:s+batch_size].to(device);x=torch.randn((len(c),self.dim),generator=gen,device=device).clamp(-1,1)
            for t in range(self.steps,0,-1):
                tv=torch.full((len(c),),float(t),device=device);_,x0=self(x,tv,c)
                b=self.beta[t];ab=self.abar[t];prev=self.abar[t-1]
                mean=(prev.sqrt()*b/(1-ab))*x0+(self.alpha[t].sqrt()*(1-prev)/(1-ab))*x
                if t>1:mean=mean+((b*(1-prev)/(1-ab)).sqrt())*torch.randn(x.shape,generator=gen,device=device)
                x=mean.clamp(-1,1)
            out.append(x.cpu())
        return torch.cat(out,0)

class ContentMLP(nn.Module):
    def __init__(self,cond_dim,dim=64,hidden=128):
        super().__init__();self.net=nn.Sequential(nn.Linear(cond_dim,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,dim))
    def forward(self,c):return self.net(c)
