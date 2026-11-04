import torch,numpy as np,scipy.sparse as sp
from backbones import *
from common import dump,ROOT

torch.set_num_threads(2);torch.manual_seed(8301);checks=[]
x=sp.csr_matrix(np.array([[1,1,0],[0,1,1],[1,0,1],[0,1,0]],np.float32));a=normalized_graph(x);dense=a.to_dense()
assert torch.allclose(dense,dense.T);checks.append('normalized_adjacency_symmetric')
e=torch.randn(7,5,requires_grad=True);out=FixedSpMM.apply(a,e);dout=dense@e
assert torch.allclose(out,dout,atol=1e-6);checks.append('CSR_forward_dense_equivalence')
g=torch.autograd.grad(out.square().sum(),e,create_graph=True)[0];gd=torch.autograd.grad(dout.square().sum(),e,create_graph=True)[0];assert torch.allclose(g,gd,atol=1e-6);checks.append('CSR_first_gradient')
gg=torch.autograd.grad(g.square().sum(),e)[0];ggd=torch.autograd.grad(gd.square().sum(),e)[0];assert torch.allclose(gg,ggd,atol=2e-6);checks.append('CSR_second_gradient')
g=torch.randn(9,64);q=(torch.ones(9,64,64)-torch.eye(64)).transpose(2,1);old=F.cosine_similarity(g[:,None,:].repeat(1,64,1),q,dim=2);new=Backbone.factor1(g);assert torch.allclose(old,new,atol=1e-6);checks.append('DimCL_fac1_exact_released_formula')
for k in ['mf','lightgcn','xsimgcl','dimcl']:
 m=Backbone(4,3,a,kind=k,dim=8,cl_cap=512);u=torch.tensor([0,1,2,3]);p=torch.tensor([0,1,2,1]);n=torch.tensor([2,0,1,0]);torch.manual_seed(25)
 l,r,c=m.objective(u,p,n);l.backward();assert torch.isfinite(l);assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None);assert m.user.grad.abs().sum()>0
 checks.append(k+'_objective_and_gradients_finite_nonzero')
 if k=='dimcl':assert all(n[0].weight.grad is not None and n[0].weight.grad.abs().sum()>0 for n in m.noises);checks.append('DimCL_four_learned_noise_networks_active')
 if k=='lightgcn':
  ego=torch.cat([m.user,m.item]);exp=(ego+dense@ego+dense@dense@ego)/3
  ue,ie,_=m.encode();assert torch.allclose(torch.cat([ue,ie]),exp,atol=1e-6);checks.append('LightGCN_ego_plus_layers_averaging')
 if k in ['xsimgcl','dimcl']:
  ego=torch.cat([m.user,m.item]);exp=(dense@ego+dense@dense@ego)/2
  ue,ie,_=m.encode();assert torch.allclose(torch.cat([ue,ie]),exp,atol=1e-6);checks.append(k+'_released_non_ego_averaging')
dump(ROOT/'results/implementation_checks.json',{'count':len(checks),'passed':checks});print(checks)
