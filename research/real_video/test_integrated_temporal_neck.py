import numpy as np
import torch
from ultralytics import YOLO
from integrated_temporal_neck import *
from run_integrated_temporal_neck import same_context

def toy():
    torch.set_num_threads(2)
    base=YOLO('yolov8s.yaml').model.float().eval()
    x=torch.rand(1,3,128,128)
    fs=backbone(base,x)
    old=tuple(torch.rand_like(v) for v in fs)
    h=w=32
    yy,xx=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    grid=torch.stack((2*(xx+.5)/w-1,2*(yy+.5)/h-1),-1)[None].float()
    q=torch.ones(1,1,h,w)
    return base,x,fs,old,(grid,q,q)

def test_native_exact_identity_initialization():
    base,x,fs,p,al=toy()
    with torch.no_grad():
        original=base(x)[0]
        for mode in MODES:
            m=make_model(base,mode,42)
            raw,g=native_raw(m,fs,p,al,mode)
            torch.testing.assert_close(decoded(m,raw),original,rtol=0,atol=0)
            assert all(not q.requires_grad for q in m.model[:10].parameters())

def test_missing_context_and_invalid_pixels():
    base,x,fs,p,al=toy()
    m=make_model(base,'product',42)
    with torch.no_grad():
        for gate in m.temporal_gate:gate.out.weight.fill_(.01)
        a,g=fuse(m,fs,None,None,'product')
        assert all(torch.equal(v,z) for v,z in zip(a,fs))
        z=torch.zeros_like(al[2])
        a,g=fuse(m,fs,p,(al[0],al[1],z),'product')
        assert all(torch.equal(v,y) for v,y in zip(a,fs))
        assert all(not w.any() for w in g)

def test_native_loss_reaches_neck_head_and_temporal_gate():
    base,x,fs,p,al=toy()
    meta=(0,0,1.,1.,128,128)
    gt=np.array([[0,1,35,35,40,60,1,1,1.],[0,2,0,0,20,20,0,2,1.]])
    for mode in MODES:
        m=make_model(base,mode,42);c=criterion(m)
        raw,w=native_raw(m,fs,p,al,mode)
        l,parts=objective(c,raw,gt,meta,128);l.backward()
        assert parts.numel()==3
        assert any(p.grad is not None and bool((p.grad!=0).any()) for p in m.model[10:22].parameters())
        assert any(p.grad is not None and bool((p.grad!=0).any()) for p in m.model[22].parameters())
        assert all(p.grad is None for p in m.model[:10].parameters())
        if mode!='native':
            assert any(p.grad is not None and bool((p.grad!=0).any()) for p in m.temporal_gate.parameters())
        assert all(bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None)

def test_person_mask_and_nonperson_gradients():
    p=torch.zeros(1,4,80,requires_grad=True);t=torch.zeros_like(p)
    t[0,1,0]=1.
    loss=PersonBCE();loss.allowed=torch.tensor([[False,False,True,True]])
    loss(p,t).sum().backward()
    assert p.grad[0,0,0]==0 and p.grad[0,1,0]<0 and p.grad[0,2,0]>0
    assert (p.grad[...,1:]==0).all()
    g=np.array([[0,1,0,0,32,32,0,2,1.],[0,2,32,32,32,32,1,1,1.]])
    target,ignore=targets(g,(0,0,1.,1.,64,64),64)
    assert len(target['bboxes'])==1 and len(ignore)==1
    allowed=allowed_cells([torch.zeros(1,144,2,2)],ignore,(0,0,1.,1.,64,64),64)
    assert allowed.tolist()==[[False,True,True,True]]

def test_context_must_be_contiguous_and_same_letterbox():
    m=(0,0,1,1,128,128);p={'index':3,'meta':m}
    assert same_context(p,4,m)
    assert not same_context(p,5,m) and not same_context(p,4,(1,0,1,1,128,128))
