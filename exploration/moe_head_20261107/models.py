"""Two small expert readouts on frozen prefill features, with a learned or fixed gate."""
import math
import numpy as np
import torch
from torch import nn


class Experts(nn.Module):
    def __init__(self,dimensions=64,learned_gate=True):
        super().__init__()
        self.experts=nn.Linear(dimensions,2,dtype=torch.float64)
        nn.init.zeros_(self.experts.weight);nn.init.zeros_(self.experts.bias)
        self.learned_gate=learned_gate
        if learned_gate:
            self.gate=nn.Linear(dimensions,2,dtype=torch.float64)
            nn.init.normal_(self.gate.weight,std=1/math.sqrt(dimensions))
            nn.init.zeros_(self.gate.bias)
        else:
            self.register_buffer('uniform_gate',torch.tensor([.5,.5],dtype=torch.float64))

    def routing(self,r):
        return torch.softmax(self.gate(r),dim=-1) if self.learned_gate else self.uniform_gate.expand(len(r),-1)

    def expert_values(self,r):return self.experts(r)

    def forward(self,r):return (self.routing(r)*self.expert_values(r)).sum(-1)


def make(kind,config):
    if kind not in ['moe','fixed_gate']:raise ValueError(kind)
    return Experts(config['projection']['dimensions'],learned_gate=kind=='moe')


def count(model):return sum(p.numel() for p in model.parameters())


def sanity():
    """Implementation checks only; all data here are synthetic."""
    checks={};torch.manual_seed(13);x=torch.randn(19,64,dtype=torch.float64)
    for kind,learned,expected in [('moe',True,260),('fixed_gate',False,130)]:
        model=Experts(learned_gate=learned)
        checks[kind+'/parameters']=count(model)==expected
        checks[kind+'/zero_initial_correction']=bool(torch.equal(model(x),torch.zeros(len(x),dtype=x.dtype)))
        g=model.routing(x)
        checks[kind+'/gate_normalized']=bool(torch.allclose(g.sum(-1),torch.ones(len(x),dtype=x.dtype),atol=1e-14))
    net=Experts();net.experts.weight.data.normal_();net.experts.bias.data.normal_()
    values=x.numpy()@net.experts.weight.detach().numpy().T+net.experts.bias.detach().numpy()
    logits=x.numpy()@net.gate.weight.detach().numpy().T+net.gate.bias.detach().numpy()
    numerator=np.exp(logits-logits.max(axis=1,keepdims=True));g=numerator/numerator.sum(axis=1,keepdims=True)
    expected=(g*values).sum(axis=1)
    checks['moe/independent_numeric']=bool(np.allclose(net(x).detach().numpy(),expected,atol=1e-12,rtol=1e-12))
    clone=Experts();clone.load_state_dict(net.state_dict())
    checks['moe/checkpoint_reproduction']=bool(torch.equal(net(x),clone(x)))
    permuted=Experts();state={k:v.detach().clone() for k,v in net.state_dict().items()}
    for k in ['experts.weight','experts.bias','gate.weight','gate.bias']:state[k]=state[k][[1,0]]
    permuted.load_state_dict(state)
    checks['moe/expert_permutation_invariant']=bool(torch.allclose(net(x),permuted(x),atol=1e-12,rtol=1e-12))
    fixed=Experts(learned_gate=False);fixed.experts.weight.data.normal_();fixed.experts.bias.data.normal_()
    affine=x@fixed.experts.weight.mean(0)+fixed.experts.bias.mean()
    checks['fixed_gate/equivalent_affine_readout']=bool(torch.allclose(fixed(x),affine,atol=1e-12,rtol=1e-12))
    toy=torch.zeros(4,64,dtype=torch.float64)
    toy[:,:2]=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],dtype=torch.float64)
    y=torch.tensor([1.,0.,0.,1.],dtype=torch.float64)
    torch.manual_seed(29);trained=Experts();opt=torch.optim.AdamW(trained.parameters(),lr=.03,weight_decay=0.)
    initial=float(torch.nn.functional.binary_cross_entropy_with_logits(trained(toy),y).detach())
    opt.zero_grad();torch.nn.functional.binary_cross_entropy_with_logits(trained(toy),y).backward()
    checks['moe/expert_gradients_at_init']=bool(trained.experts.weight.grad.norm()>0)
    opt.step();opt.zero_grad();torch.nn.functional.binary_cross_entropy_with_logits(trained(toy),y).backward()
    checks['moe/gate_gradients_after_expert_step']=bool(trained.gate.weight.grad.norm()>0)
    for _ in range(200):
        opt.zero_grad();ll=torch.nn.functional.binary_cross_entropy_with_logits(trained(toy),y)
        ll.backward();opt.step()
    final=float(torch.nn.functional.binary_cross_entropy_with_logits(trained(toy),y).detach())
    checks['moe/learn_interaction_toy']=final<.1 and final<initial/3
    checks={k:bool(v) for k,v in checks.items()};assert all(checks.values()),checks
    return {'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':all(checks.values()),
            'toy':{'initial_nll':initial,'final_nll':final,'scope':'Synthetic implementation check, not a research evaluation'}}
