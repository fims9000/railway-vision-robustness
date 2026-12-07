import torch
from tone_adapter import Tone

def test_identity_and_padding():
    t=Tone();x=torch.rand(3,3,16,20);m=torch.ones(3,1,16,20);m[:,:,:3]=0
    assert torch.allclose(t(x,m),x,atol=2e-6)
    with torch.no_grad():t.weight.normal_()
    y=t(x,m);assert torch.equal(y[:,:,:3],x[:,:,:3]);assert y.min()>=0 and y.max()<=1.000001

def test_monotonicity():
    t=Tone()
    with torch.no_grad():t.weight.normal_(0,2)
    a=torch.linspace(0,1,1001).reshape(1,1,1,-1).repeat(1,3,1,1)
    y=t(a,torch.ones_like(a[:,:1]))
    assert (torch.diff(y,dim=-1)>0).all() and torch.allclose(y[...,0],a[...,0]) and torch.allclose(y[...,-1],a[...,-1],atol=1e-6)

def test_gradient():
    t=Tone();x=torch.rand(2,3,8,8);y=t(x,torch.ones_like(x[:,:1]));y.square().mean().backward()
    assert t.weight.grad is not None and t.weight.grad.abs().sum()>0
