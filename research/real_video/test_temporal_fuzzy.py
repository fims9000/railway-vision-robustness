import numpy as np
import torch
from temporal_features_fuzzy import alignment,level_alignment,warp,fuse_level,TemporalDetector,METHODS
from temporal_fuzzy_plan import windows
from run_temporal_fuzzy import metric

def test_flow_direction_and_consistency():
    h=w=16;cur=np.zeros((h,w),np.uint8);prev=np.zeros_like(cur)
    cur[4:8,5:9]=200;prev[4:8,3:7]=200
    f=np.zeros((h,w,2),np.float32);f[:,:,0]=-2;r=-f
    mask=np.ones((h,w),bool)
    a=alignment(cur,prev,f,r,mask,mask);g,q,v=level_alignment(*a,(h,w))
    old=warp(torch.from_numpy(prev.astype(np.float32))[None,None],g)
    assert torch.allclose(old[0,0,:,2:],torch.from_numpy(cur.astype(np.float32))[:,2:],atol=1e-4)
    assert q[0,0,5,6]>.99 and v[0,0,5,0]==0
    bad=alignment(cur,prev,f,f,mask,mask)
    assert bad[1][0,0,5,6]<.2

def test_fusion_guard_and_bounds():
    h=w=8;mask=np.ones((h,w),bool);gray=np.zeros((h,w),np.uint8);f=np.zeros((h,w,2),np.float32)
    a=alignment(gray,gray,f,f,mask,mask)
    cur=torch.ones(1,4,h,w);prev=cur*2;p=torch.full((1,1,h,w),.05);prior=torch.ones_like(p)
    out,diag=fuse_level(cur,prev,p,prior,a,torch.ones_like(p))
    assert set(out)==set(METHODS)
    assert torch.allclose(out['fuzzy_min'],cur*1.5,atol=1e-6)
    out,_=fuse_level(cur,prev,p,torch.zeros_like(p),a,torch.ones_like(p))
    assert torch.equal(out['fuzzy_min'],cur) and torch.equal(out['product'],cur)
    bad=(a[0],a[1]*0,a[2]*0)
    out,_=fuse_level(cur,prev,p,prior,bad,torch.ones_like(p))
    for m in ('flow_mean','cosine','product','fuzzy_min'):assert torch.equal(out[m],cur)

def test_windows_no_cross_source_or_gap():
    pairs=[(f'/x/label/a_{i:03}.xml',f'/x/image/a_{i:03}.png') for i in list(range(1,7))+list(range(9,14))]
    q=windows(pairs)
    assert len(q)==2 and sum(len(x['rows']) for x in q)==11
    assert all(b[0]==a[0]+1 for x in q for a,b in zip(x['rows'],x['rows'][1:]))

def test_matching_ignores_and_small():
    g=np.array([[1,1,0,0,10,20,1,1,1],[1,2,30,30,10,20,0,1,1]],float)
    p=np.array([[0,0,10,20,.8],[30,30,10,20,.8],[70,70,10,20,.8]])
    o,ids=metric(g,p,(0,0,1,1,100,100),True)
    assert (o['tp'],o['fp'],o['fn'],o['ignored'],o['small_tp'])==(1,1,0,1,1) and ids=={1:True}

def test_real_yolo_head_and_causal_reset():
    from ultralytics import YOLO
    from dual_infer import prepare
    from dual_head import unpack
    torch.set_num_threads(2)
    m=YOLO('yolov8s.yaml',verbose=False).model.float().eval()
    d=TemporalDetector(m,size=128,flow_size=64)
    im=np.random.default_rng(42).integers(0,256,(96,128,3),dtype=np.uint8)
    with torch.no_grad():x,meta=prepare([im],128);raw=unpack(m(x)[0],meta,128)[0]
    p,_,_,_,used=d.step(im)
    assert not used
    for v in p.values():np.testing.assert_array_equal(v,raw)
    p,_,_,diag,used=d.step(im)
    assert used and set(diag)==set(METHODS[1:])
    d.reset();p,_,_,_,used=d.step(im)
    assert not used
    for v in p.values():np.testing.assert_array_equal(v,raw)
