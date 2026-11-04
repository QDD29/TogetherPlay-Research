"""CPU adaptation of MF, LightGCN, XSimGCL, and the released DimCL algorithm.
Original sources are documented in provenance/SOURCES_AND_ADAPTATIONS.md. No cold edges accepted.
"""
from __future__ import annotations
import math
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

def normalized_graph(x: sp.csr_matrix):
    a=sp.bmat([[None,x],[x.T,None]],format='csr',dtype=np.float32)
    d=np.asarray(a.sum(axis=1)).ravel();inv=np.zeros_like(d);mask=d>0;inv[mask]=d[mask]**-.5
    a=(sp.diags(inv)@a@sp.diags(inv)).tocsr();a.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(a.indptr.astype(np.int64)),torch.from_numpy(a.indices.astype(np.int64)),torch.from_numpy(a.data),size=a.shape)

class FixedSpMM(torch.autograd.Function):
    """Fixed symmetric CSR multiplication, including correct double derivatives."""
    @staticmethod
    def forward(ctx,a,x):
        ctx.save_for_backward(a)
        return torch.sparse.mm(a,x)
    @staticmethod
    def backward(ctx,g):
        a,=ctx.saved_tensors
        return None,FixedSpMM.apply(a,g.contiguous())

def nce(x,y,temp=.2):
    x=F.normalize(x,dim=-1);y=F.normalize(y,dim=-1)
    return F.cross_entropy(x@y.T/temp,torch.arange(len(x),device=x.device))

def bpr(u,p,n):return F.softplus(-(u*(p-n)).sum(-1)).mean()
def upstream_rec(u,p,n):return -(torch.sigmoid((u*(p-n)).sum(-1))+1e-5).log().mean()

class Backbone(nn.Module):
    def __init__(self,nu,ni,adj,kind='mf',dim=64,layers=2,eps=.2,temp=.2,cl_weight=.1,cl_cap=512):
        super().__init__();self.nu=nu;self.ni=ni;self.kind=kind;self.layers=layers;self.eps=eps;self.temp=temp;self.cl_weight=cl_weight;self.cl_cap=cl_cap
        self.user=nn.Parameter(torch.empty(nu,dim));self.item=nn.Parameter(torch.empty(ni,dim))
        nn.init.xavier_uniform_(self.user);nn.init.xavier_uniform_(self.item)
        self.register_buffer('adj',adj)
        if kind=='dimcl':self.noises=nn.ModuleList([nn.Sequential(nn.Linear(dim,dim,bias=False),nn.GELU()) for _ in range(4)])
    def encode(self,perturbed=False):
        ego=torch.cat([self.user,self.item]);all_emb=[ego] if self.kind=='lightgcn' else []
        if self.kind=='mf':return self.user,self.item,None
        first=None
        for k in range(self.layers):
            ego=FixedSpMM.apply(self.adj,ego)
            if perturbed and self.kind=='xsimgcl':ego=ego+torch.sign(ego)*F.normalize(torch.rand_like(ego),dim=-1)*self.eps
            all_emb.append(ego)
            if k==0:first=ego
        out=torch.stack(all_emb).mean(0)
        return out[:self.nu],out[self.nu:],first
    def selected(self,ids):
        ids=torch.unique(ids)
        if len(ids)>self.cl_cap:ids=ids[torch.randperm(len(ids))[:self.cl_cap]]
        return ids
    @staticmethod
    def factor1(g):
        # Algebraically equivalent to released fac1 (ones-minus-eye semantics).
        return (g.sum(-1,keepdim=True)-g)/(g.norm(dim=-1,keepdim=True).clamp_min(1e-8)*math.sqrt(g.shape[-1]-1))
    def factors(self,e,n1,n2,idx):
        loss=nce((e+n1)[idx],(e+n2)[idx],self.temp)
        g1,g2=torch.autograd.grad(loss,(n1,n2),retain_graph=True,create_graph=False)
        f1=self.factor1(g1.detach()),self.factor1(g2.detach())
        f2=torch.sigmoid(torch.exp((e*n1/self.temp).clamp(max=20))),torch.sigmoid(torch.exp((e*n2/self.temp).clamp(max=20)))
        return f1,f2
    @staticmethod
    def intra(factors):
        a,b=factors
        w1=F.gumbel_softmax(torch.stack([a,1-a],-1),tau=1e-3,hard=True)
        w2=F.gumbel_softmax(torch.stack([b,1-b],-1),tau=1e-3,hard=True)
        w=w1+w2;return (w-(w>1).to(w.dtype))[...,0]
    def dimcl_loss(self,uemb,iemb,users,pos,neg,uid,iid):
        un1,un2=self.noises[0](uemb),self.noises[1](uemb)
        inn1,inn2=self.noises[2](iemb),self.noises[3](iemb)
        uf=self.factors(uemb,un1,un2,uid);itf=self.factors(iemb,inn1,inn2,iid)
        u1,u2=uemb+un1,uemb+un2;i1,i2=iemb+inn1,iemb+inn2
        l1=upstream_rec(u1[users],i1[pos],i1[neg]);l2=upstream_rec(u2[users],i2[pos],i2[neg])
        gu1,gi1=torch.autograd.grad(l1,(self.user,self.item),create_graph=True,retain_graph=True)
        gu2,gi2=torch.autograd.grad(l2,(self.user,self.item),create_graph=True,retain_graph=True)
        fu3=torch.sigmoid(gu1*gu2);fi3=torch.sigmoid(gi1*gi2)
        wu3=F.gumbel_softmax(torch.stack([1-fu3,fu3],-1),tau=1e-3,hard=True)[...,0]
        wi3=F.gumbel_softmax(torch.stack([1-fi3,fi3],-1),tau=1e-3,hard=True)[...,0]
        # Same factor pairing as released generate_factors and denoise.
        wu=self.intra(uf[0])*self.intra(uf[1])*wu3
        wi=self.intra(itf[0])*self.intra(itf[1])*wi3
        return nce((uemb+wu*un1)[uid],(uemb+wu*un2)[uid],self.temp)+nce((iemb+wi*inn1)[iid],(iemb+wi*inn2)[iid],self.temp)
    def objective(self,users,pos,neg,reg=1e-4):
        ue,ie,first=self.encode(perturbed=self.kind=='xsimgcl')
        rank=bpr(ue[users],ie[pos],ie[neg]);contrast=rank*0
        if self.kind in ('xsimgcl','dimcl'):
            uid=self.selected(users);iid=self.selected(pos)
            if self.kind=='xsimgcl':contrast=nce(ue[uid],first[:self.nu][uid],self.temp)+nce(ie[iid],first[self.nu:][iid],self.temp)
            else:contrast=self.dimcl_loss(ue,ie,users,pos,neg,uid,iid)
        regularizer=(self.user[users].square().sum(-1)+self.item[pos].square().sum(-1)+self.item[neg].square().sum(-1)).mean()*reg
        return rank+self.cl_weight*contrast+regularizer,rank.detach(),contrast.detach()
