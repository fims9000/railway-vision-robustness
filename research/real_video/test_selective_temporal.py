import numpy as np
import torch
from selective_temporal import selective_dense,priority_merge,SelectiveDetector,METHODS,PROTECT,CAP

def test_anchor_geometry_and_class_winner():
    a=torch.zeros(1,84,5);b=a.clone()
    a[:,:4,:]=1;b[:,:4,:]=2
    a[:,4,:]=torch.tensor([.8,.5,.3,.5,.8])
    b[:,4,:]=torch.tensor([.2,.3,.6,.8,.3])
    a[:,5,4]=.9 # not a raw person winner; never protected
    c=selective_dense(a,b)
    torch.testing.assert_close(c[0,4],torch.tensor([.8,.3,.6,.8,.3]))
    torch.testing.assert_close(c[0,0],torch.tensor([1.,1.,2.,1.,2.]))
    torch.testing.assert_close(c[0,5],torch.zeros(5))
    assert torch.equal(a[0,4],torch.tensor([.8,.5,.3,.5,.8]))

def test_preserve_high_and_allow_suppression_and_recovery():
    a=np.array([[0,0,10,10,.7],[50,50,10,10,.5]],np.float32)
    b=np.array([[0,0,10,10,.99],[100,100,10,10,.45]],np.float32)
    x=priority_merge(a,b)
    np.testing.assert_array_equal(x,a[[0]].tolist()+b[[1]].tolist())
    assert len(x)==2 and not np.any(x[:,0]==50)
    # No class probabilities or geometry are modified in accepted boxes.
    assert x[0,4]==a[0,4]

def test_empty_and_cap():
    a=np.empty((0,5));b=np.array([[k*20,0,10,10,.5] for k in range(CAP)])
    assert np.array_equal(priority_merge(a,b),b)
    a=b.copy();a[:,4]=.9
    assert np.array_equal(priority_merge(a,b),a)
    assert priority_merge(np.empty((0,5)),np.empty((0,5))).shape==(0,5)

def test_actual_head_and_reset():
    from ultralytics import YOLO
    from temporal_features_fuzzy import TemporalDetector
    torch.set_num_threads(2)
    m=YOLO('yolov8s.yaml',verbose=False).model.float().eval()
    a=TemporalDetector(m,size=128,flow_size=64)
    b=SelectiveDetector(m,size=128,flow_size=64)
    x=np.random.default_rng(42).integers(0,256,(96,128,3),dtype=np.uint8)
    for k in range(2):
        p,_,_,_,used=a.step(x);q,_,_,_,used2=b.step(x)
        assert used==used2 and set(q)==set(METHODS)
        for tag in ('raw','product','cosine'):np.testing.assert_array_equal(q[tag],p[tag])
        if not used:
            for v in q.values():np.testing.assert_array_equal(v,p['raw'])
    b.reset();q,_,_,_,used=b.step(x)
    assert not used
    for v in q.values():np.testing.assert_array_equal(v,q['raw'])
