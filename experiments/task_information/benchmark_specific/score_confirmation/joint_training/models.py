"""Joint-outcome MoE and matched neural controls on frozen solver features."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SuccessMoE(nn.Module):
    def __init__(self, dimension, experts=3):
        super().__init__()
        self.experts=nn.Linear(dimension,experts)
        self.gate=nn.Linear(dimension,experts)

    def components(self,x):
        return self.gate(x),self.experts(x)

    def forward(self,x):
        gate,experts=self.components(x)
        return (gate.softmax(-1)*experts.sigmoid()).sum(-1)

    def data_loss(self,x,y):
        gate,experts=self.components(x)
        log_gate=gate.log_softmax(-1)
        log_p=torch.logsumexp(log_gate+F.logsigmoid(experts),dim=-1)
        log_not_p=torch.logsumexp(log_gate+F.logsigmoid(-experts),dim=-1)
        return -(y*log_p+(1-y)*log_not_p)

    def initialize(self,prior,warm_weight=None,warm_bias=None):
        d=self.experts.in_features
        nn.init.normal_(self.gate.weight,std=.05/math.sqrt(d))
        nn.init.zeros_(self.gate.bias)
        with torch.no_grad():
            if warm_weight is None:
                nn.init.normal_(self.experts.weight,std=1/math.sqrt(d))
                self.experts.bias.fill_(math.log(prior/(1-prior)))
            else:
                self.experts.weight.copy_(warm_weight.expand_as(self.experts.weight))
                self.experts.weight.add_(torch.randn_like(self.experts.weight)*(.05/math.sqrt(d)))
                self.experts.bias.fill_(float(warm_bias))


class SuccessMLP(nn.Module):
    def __init__(self,dimension,width,prior):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dimension,width),nn.ReLU(),nn.Dropout(.3),nn.Linear(width,1))
        nn.init.constant_(self.net[-1].bias,math.log(prior/(1-prior)))

    def forward(self,x):return self.net(x).squeeze(-1).sigmoid()
    def data_loss(self,x,y):return F.binary_cross_entropy_with_logits(self.net(x).squeeze(-1),y,reduction='none')


def gradient_check():
    """Check the actual BCE routing gradient, without regularization auxiliaries."""
    torch.manual_seed(467)
    m=SuccessMoE(5).double();x=torch.randn(19,5,dtype=torch.float64);y=torch.randint(0,2,(19,)).double()
    a,e=m.components(x);a.retain_grad();g=a.softmax(-1);pk=e.sigmoid();p=(g*pk).sum(-1)
    lp=torch.logsumexp(a.log_softmax(-1)+F.logsigmoid(e),-1)
    ln=torch.logsumexp(a.log_softmax(-1)+F.logsigmoid(-e),-1)
    loss=-(y*lp+(1-y)*ln).mean();loss.backward()
    expected=((p-y)/(p*(1-p)))[:,None]*g*(pk-p[:,None])/len(y)
    assert torch.allclose(a.grad,expected,atol=1e-11,rtol=1e-10)
    gate_norm=float(m.gate.weight.grad.norm());expert_norm=float(m.experts.weight.grad.norm())
    assert gate_norm>0 and expert_norm>0
    before={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=.001);opt.step()
    assert not torch.equal(before['gate.weight'],m.gate.weight)
    assert not torch.equal(before['experts.weight'],m.experts.weight)
    with torch.no_grad():
        stable=m.data_loss(x,y);direct=F.binary_cross_entropy(m(x),y,reduction='none')
        assert torch.allclose(stable,direct,atol=1e-12,rtol=1e-12)
        m.experts.weight.mul_(1e5);assert torch.isfinite(m.data_loss(x,y)).all()
    return {'joint_bce_gradient_formula':True,'gate_and_expert_updated':True,'stable_loss_equals_direct_bce':True,
            'extreme_logits_finite':True,'gate_bce_gradient_norm':gate_norm,'expert_bce_gradient_norm':expert_norm}
