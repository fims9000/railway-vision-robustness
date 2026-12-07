import numpy as np
import torch
from torch import nn
from dual_head import accept,shared_forward,verify_backbone

def test_gate_keeps_baseline_and_drops_duplicates():
    a=np.array([[0,0,20,20,.8],[50,50,20,20,.05]])
    b=np.array([[0,0,20,20,.9],[50,50,20,20,.7],[100,100,20,20,.3]])
    r=accept(a,b,.25,.6)
    assert np.array_equal(r[0],a[0]) and np.array_equal(r[1],b[1]) and len(r)==2
    assert len(accept(a,b,1.01,1.01))==0

class MutatingHead(nn.Module):
    def __init__(self,k):super().__init__();self.k=k
    def forward(self,x):
        x[0]=x[0]*self.k
        return x[0],x

class Toy(nn.Module):
    def __init__(self,k):
        super().__init__();self.model=nn.ModuleList([nn.Identity(),MutatingHead(k)])
    def forward(self,x):return self.model[-1]([self.model[0](x)])

def test_capture_before_mutating_head():
    a,b=Toy(2),Toy(3);verify_backbone(a,b)
    x=torch.ones(2,3);p,q=shared_forward(a,b,x)
    assert torch.equal(p,2*x) and torch.equal(q,3*x)

def test_head_only_without_original():
    a=np.empty((0,5));b=np.array([[0,0,20,20,.8],[1,1,20,20,.7]])
    assert np.array_equal(accept(a,b,.25,.5),b[:1])
