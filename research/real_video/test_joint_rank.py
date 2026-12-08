import numpy as np,torch
from ultralytics import YOLO
from joint_rank import *
from dual_infer import prepare
from ultralytics.utils.loss import v8DetectionLoss

def fixture():
    torch.set_num_threads(1);torch.manual_seed(42)
    model=YOLO('yolov8n.yaml',verbose=False).model.float().eval()
    return model

def test_joint_decode_identity():
    model=fixture();x=torch.rand(2,3,128,128)
    for name in TRAINED:
        m,c=make_joint(model,name)
        with torch.no_grad():
            p,r,raw,z,a=forward_raw(m,x,c)
            torch.testing.assert_close(p,raw,rtol=1e-6,atol=1e-7)
            torch.testing.assert_close(p,m.model[-1]._inference(r),rtol=1e-6,atol=1e-7)
        assert bool(any(q.requires_grad for q in m.parameters()))==(name in JOINT)
        if c is not None:
            with torch.no_grad():c.blocks[0][-1].bias.fill_(.3)
            p,r,raw,z,a=forward_raw(m,x,c)
            assert torch.equal(p[:,:4],raw[:,:4]) and torch.equal(p[:,5:],raw[:,5:])
            assert not torch.equal(z,a)
            assert float((a-z).abs().max().detach())<=GAMMA+1e-6
            torch.testing.assert_close(p,m.model[-1]._inference(r),rtol=1e-6,atol=1e-7)

def test_ranking_gradient_visual_neck_path():
    model=fixture();m,c=make_joint(model,'M7')
    with torch.no_grad():c.blocks[0][-1].weight.fill_(.2)
    _,_,_,z,a,f=forward_raw(m,torch.rand(1,3,128,128),c,return_features=True)
    # Detach original class logits AND their score inputs. Any surviving
    # gradient into neck must travel through the visual residual branch.
    feature=torch.cat((f[0][...,:-2],f[0][...,-2:].detach()),-1)
    d=c.residual(0,feature)[0]
    v=torch.stack((-2.+d[0],2.+d[8]))
    r,n=rank_loss(v,torch.tensor([-2.,2.]),torch.tensor([1.,0.]))
    assert n==1 and r.requires_grad
    gs=torch.autograd.grad(r,[p for q in m.model[10:-1] for p in q.parameters()]+list(c.parameters()),allow_unused=True)
    n=sum(1 for q in m.model[10:-1] for p in q.parameters())
    assert any(g is not None and g.abs().max()>0 for g in gs[:n])
    assert any(g is not None and g.abs().max()>0 for g in gs[n:])
    assert all(not p.requires_grad for q in m.model[:10] for p in q.parameters())

def test_native_loss_consumes_corrected_logits():
    m,c=make_joint(fixture(),'M6');m.args=SimpleNamespace(**DEFAULT_CFG_DICT)
    rows=[dict(im=np.full((128,128,3),100,np.uint8),gt=np.array([[0,0,20,20,40,40,1,1,1.]]))]
    X,_,_,target=make_input(rows,128)
    _,r,*_=forward_raw(m,X,c)
    native=v8DetectionLoss(m);loss=native(r,target)[0].sum();loss.backward()
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in c.parameters())
    assert any(p.grad is not None and p.grad.abs().max()>0 for q in m.model[10:-1] for p in q.parameters())
    assert all(p.grad is None for q in m.model[:10] for p in q.parameters())

def test_teacher_preservation_is_fixed_not_current_residual():
    p=torch.zeros(84,4);p[:4,0]=torch.tensor([10,10,20,20]);p[:4,1]=torch.tensor([60,60,20,20]);p[:4,2]=torch.tensor([15,15,20,20]);p[:4,3]=torch.tensor([80,80,10,10]);p[4]=torch.tensor([.1,.9,.4,.8])
    gt=np.array([[0,0,0,0,20,20,1,1,1.]])
    z=torch.tensor([-2.,2.,-1.,2.]);a=torch.tensor([-1.,1.,-1.,1.],requires_grad=True)
    teacher=dict(z=torch.tensor([2.,-8.,0.,2.]),label=torch.tensor([1,0,-1,0]))
    cls,r,pres,ct=aux_frame(p,z,a,gt,(0,0,1.,1.,128,128),'x',teacher)
    assert ct['positive']==1 and ct['negative']==2 and ct['pairs']==2 and ct['preserved']==2
    assert torch.isclose(pres,torch.tensor(45.))
    (cls+r+pres).backward();assert a.grad[2]==0

def test_train_frozen_control():
    m=fixture();rows=[dict(id='x',im=np.full((128,128,3),100,np.uint8),gt=np.array([[0,0,20,20,40,40,1,1,1.]]))]
    teacher=teacher_rows(m,rows,128,1)
    for name in ('M2b','M4','M6'):
        a,c,info=train_joint(m,name,rows,teacher,epochs=1,size=128,batch=1)
        assert info['steps']==1 and info['frozen_state_verified']
        assert (info['detector_delta_l2']>0)==(name in JOINT)
        if c is not None:assert info['corrector_delta_l2']>0
