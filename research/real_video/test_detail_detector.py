import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss
from detail_detector import DetailInjection,extract,make_student,raw_head,predict,adapted_features,batch_schedule

def test_phase_vs_pool_information_and_initial_identity():
    a=DetailInjection(2,4,'phase_detail',rank=4)
    b=DetailInjection(2,4,'pooled_detail',rank=4)
    b.load_state_dict(a.state_dict())
    p2=torch.arange(2*8*8,dtype=torch.float32).reshape(1,2,8,8)
    p3=torch.randn(1,4,4,4)
    assert not torch.equal(a.phases(p2),b.phases(p2))
    assert torch.equal(a(p2,p3),p3) and torch.equal(b(p2,p3),p3)
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
    a(p2,p3).square().mean().backward()
    assert a.out.weight.grad.abs().sum()>0

def test_group_schedule():
    groups={'a':[1,2,3],'b':[4],'c':[5,6],'d':[7,8]}
    a=batch_schedule(groups,42,0)
    assert a==batch_schedule(groups,42,0) and len(a)==3
    assert set(x[0] for x in a)=={1,2,3} and all(x[1]==4 for x in a)

def test_real_yolov8s_graph_and_loss():
    torch.set_num_threads(2);torch.manual_seed(42)
    base=YOLO('yolov8s.yaml',verbose=False).model.float().eval()
    for p in base.parameters():p.requires_grad_(False)
    x=torch.rand(2,3,128,128)
    with torch.no_grad():
        f=extract(base,x)
        torch.testing.assert_close(base(x)[0],predict(base,f),rtol=0,atol=0)
    channels=[v.shape[1] for v in f]
    batch=dict(batch_idx=torch.tensor([0.,1.]),cls=torch.zeros(2,1),bboxes=torch.tensor([[.45,.45,.2,.2],[.5,.5,.1,.15]]))
    for mode in ('native_head','pooled_detail','phase_detail'):
        m=make_student(base,mode,42,channels)
        with torch.no_grad():torch.testing.assert_close(predict(base,f),predict(m,f),rtol=0,atol=0)
        raw=raw_head(m,f)
        with torch.no_grad():_,native=m.model[-1](adapted_features(m,f));assert all(torch.equal(a,b) for a,b in zip(raw,native))
        loss=v8DetectionLoss(m)(raw,batch)[0].sum();assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.model[-1].parameters() if p.requires_grad)
        assert all(p.grad is None for p in m.model[:-1].parameters())
        if mode!='native_head':assert m.rail_detail.out.weight.grad.abs().sum()>0
