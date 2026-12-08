import numpy as np
import torch
from distill_rank import *
from ultralytics import YOLO

def test_split_boundary():
    held=[]
    for i in range(3):
        s=split(i)
        assert not set(s['fit'])&set(s['evaluation'])
        assert not set(s['tune'])&set(s['evaluation'])
        assert not (set(s['fit'])|set(s['tune'])|set(s['evaluation']))&set(TEST+STRESS)
        held.extend(s['evaluation'])
    assert sorted(held)==sorted(DEV)

def test_balanced_reproducibility():
    g={'a':[dict(group='a',id=str(i)) for i in range(3)],'b':[dict(group='b',id='x')]}
    a=balanced_batches(g,42,0);b=balanced_batches(g,42,0)
    assert a==b and len(a)==3
    assert all([x['group'] for x in r]==['a','b'] for r in a)
    assert len({r[0]['id'] for r in a})==3

def test_teacher_masks_no_wrong_labels():
    t=torch.tensor([4.,4.,-7.,-7.,4.,-7.,4.,-7.])
    y=torch.tensor([1,0,1,0,-1,-1,1,0])
    x=teacher_masks(t,y,[4,4],'x')
    assert [v.tolist() for v in x[0]]==[[0],[3]]
    assert [v.tolist() for v in x[1]]==[[2],[3]]

def test_kl_detach_identity():
    t=torch.tensor([3.,-4.],requires_grad=True);s=t.detach().clone().requires_grad_()
    assert float(bernoulli_kl(s,t).abs().max())<1e-6
    s2=torch.tensor([-2.,2.],requires_grad=True)
    v=bernoulli_kl(s2,t).sum();v.backward()
    assert float(v)>0 and s2.grad[0]<0 and s2.grad[1]>0 and t.grad is None

def test_distill_geometry_and_feature_tether():
    t=torch.tensor([4.,4.,-8.,-8.]);a=torch.zeros(4,requires_grad=True)
    ty=torch.tensor([1,0,0,-1]);sy=torch.tensor([0,0,0,-1])
    sf=torch.ones(4,5,requires_grad=True);tf=torch.zeros(4,5,requires_grad=True)
    dl,df,ct=distill_terms(a,t,sy,ty,[sf],[tf],'x')
    assert ct==dict(kd_logit_pos=0,kd_logit_neg=1,kd_feature_pos=1,kd_feature_neg=1)
    (dl+df).backward()
    assert a.grad[0]==0 and a.grad[2]>0
    assert sf.grad[0,:-2].abs().sum()>0 and sf.grad[1].abs().sum()==0
    assert sf.grad[:,-2:].abs().sum()==0 and tf.grad is None

def test_real_model_kd_gradient():
    torch.set_num_threads(1)
    base=YOLO('yolov8n.yaml',verbose=False).model.float().eval()
    for p in base.parameters():p.requires_grad_(False)
    m,c=make_student(base,'M8',42)
    # Perturb a trainable convolution; fixed teacher on the same input.
    with torch.no_grad():
        next(p for p in m.model[10:-1].parameters() if p.requires_grad).add_(.01)
        c.blocks[0][-1].bias.fill_(.25)
    X=torch.rand(1,3,128,128)
    _,_,_,_,a,f=forward_raw(m,X,c,True)
    with torch.no_grad():_,_,_,t,_,tf=forward_raw(base,X,return_features=True)
    # Synthetic verified masks exercise real neck and correction gradients.
    t=t.clone();t[0,0]=4.;t[0,1]=-8.
    labels=torch.full((a.shape[1],),-1,dtype=torch.int8);labels[0]=1;labels[1]=0
    dl,df,_=distill_terms(a[0],t[0],labels,labels,[v[0] for v in f],[v[0] for v in tf],'x')
    neck=[p for q in m.model[10:-1] for p in q.parameters() if p.requires_grad]
    assert grad_present(dl,neck) and grad_present(df,neck)
    assert all(p.grad is None for p in base.parameters())

def test_calibration_rejects_group_loss():
    rows={}
    for g in ('a','b'):
        grids={m:[[0,0] for _ in GRID] for m in METHODS}
        grids['raw'][GRID.index(.25)]=[3,2]
        grids['M8'][GRID.index(.4)]=[6,1] if g=='a' else [2,0]
        rows[g]=dict(fixed={'raw25':{'tp':3,'fp':2}},grid=grids)
    c=calibrate(rows)
    assert c['methods']['M8']['pooled_tp']==8
    assert not c['methods']['M8']['eligible'] and c['selected']!='M8'
