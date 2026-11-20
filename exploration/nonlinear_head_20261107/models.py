"""Small residual heads; the solver and original logistic head stay frozen."""
import math
import numpy as np
import torch
from torch import nn


class Bilinear(nn.Module):
    def __init__(self, dimensions=64, channels=8):
        super().__init__()
        self.U=nn.Parameter(torch.randn(channels,dimensions,dtype=torch.float64)/math.sqrt(dimensions))
        self.V=nn.Parameter(torch.randn(channels,dimensions,dtype=torch.float64)/math.sqrt(dimensions))
        self.a=nn.Parameter(torch.zeros(channels,dtype=torch.float64))

    def forward(self,r):
        return ((r@self.U.T)*(r@self.V.T))@self.a


class MLP(nn.Module):
    def __init__(self,dimensions=64,width=16):
        super().__init__()
        self.hidden=nn.Linear(dimensions,width,dtype=torch.float64)
        self.output=nn.Linear(width,1,dtype=torch.float64)
        nn.init.normal_(self.hidden.weight,std=1/math.sqrt(dimensions))
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,r):
        return self.output(torch.nn.functional.gelu(self.hidden(r))).squeeze(-1)


class Linear(nn.Module):
    def __init__(self,dimensions=64):
        super().__init__()
        self.output=nn.Linear(dimensions,1,dtype=torch.float64)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,r):
        return self.output(r).squeeze(-1)


def make(kind,config):
    d=config['projection']['dimensions'];a=config['architecture']
    if kind=='bilinear':return Bilinear(d,a['bilinear_channels'])
    if kind=='mlp_residual':return MLP(d,a['mlp_width'])
    if kind=='linear_residual':return Linear(d)
    raise ValueError(kind)


def count(model):
    return sum(p.numel() for p in model.parameters())


def sanity():
    """Independent numeric and learning checks on synthetic inputs only."""
    checks={};torch.manual_seed(13)
    x=torch.randn(17,64,dtype=torch.float64)
    for kind,model,expected in [('bilinear',Bilinear(),1032),('mlp_residual',MLP(),1057),('linear_residual',Linear(),65)]:
        checks[kind+'/parameters']=count(model)==expected
        checks[kind+'/zero_initial_correction']=bool(torch.equal(model(x),torch.zeros(len(x),dtype=x.dtype)))
    net=Bilinear();net.a.data.normal_()
    actual=net(x).detach().numpy()
    U,V,a=[p.detach().numpy() for p in [net.U,net.V,net.a]]
    expected=np.array([sum(a[j]*np.dot(U[j],row)*np.dot(V[j],row) for j in range(8)) for row in x.numpy()])
    checks['bilinear/independent_numeric']=bool(np.allclose(actual,expected,atol=1e-12,rtol=1e-12))
    clone=Bilinear();clone.load_state_dict(net.state_dict())
    checks['bilinear/checkpoint_reproduction']=bool(torch.equal(net(x),clone(x)))
    # A pure interaction cannot be separated by an additive logit on x1,x2.
    toy=torch.zeros(4,64,dtype=torch.float64)
    toy[:,:2]=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],dtype=torch.float64)
    y=torch.tensor([1.,0.,0.,1.],dtype=torch.float64)
    torch.manual_seed(29);learned=Bilinear();optimizer=torch.optim.AdamW(learned.parameters(),lr=.03,weight_decay=0.)
    initial=float(torch.nn.functional.binary_cross_entropy_with_logits(learned(toy),y).detach())
    optimizer.zero_grad();ll=torch.nn.functional.binary_cross_entropy_with_logits(learned(toy),y);ll.backward()
    checks['bilinear/output_gradient_at_init']=bool(learned.a.grad.norm()>0)
    optimizer.step();optimizer.zero_grad()
    torch.nn.functional.binary_cross_entropy_with_logits(learned(toy),y).backward()
    checks['bilinear/projection_gradients_after_output_step']=bool(learned.U.grad.norm()>0 and learned.V.grad.norm()>0)
    for _ in range(160):
        optimizer.zero_grad();ll=torch.nn.functional.binary_cross_entropy_with_logits(learned(toy),y)
        ll.backward();optimizer.step()
    final=float(torch.nn.functional.binary_cross_entropy_with_logits(learned(toy),y).detach())
    checks['bilinear/learn_interaction_toy']=final<.1 and final<initial/3
    checks={k:bool(v) for k,v in checks.items()}
    assert all(checks.values()),checks
    return {'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':all(checks.values()),
            'toy':{'initial_nll':initial,'final_nll':final,'scope':'Synthetic implementation check, not a research evaluation'}}
