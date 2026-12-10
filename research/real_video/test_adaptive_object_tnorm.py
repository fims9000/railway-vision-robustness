import numpy as np
from adaptive_object_tnorm import empirical_cdf,adaptive_membership,size_bin,pool,output,add_adaptive_local_scores

def test_empirical_cdf_monotonic_and_ties():
    x=[.1,.2,.2,.4]
    assert empirical_cdf(.1,x)<empirical_cdf(.2,x)<empirical_cdf(.4,x)
    assert 0<empirical_cdf(.2,x)<1 and empirical_cdf(.2,[])==.5

def test_scale_conditioned_membership_shrinks_to_global():
    allv=[.1,.2,.3,.4,.5,.6,.7,.8];small=[.1,.2]
    m=adaptive_membership(.2,small,allv)
    assert 0<m<1 and m==adaptive_membership(.2,small,allv)
    assert size_bin(31.99)==0 and size_bin(32)==1 and size_bin(64)==2

def test_pool_requires_two_distinct_frames_and_uses_soft_geometry():
    current=np.empty((0,5))
    near={-1:np.array([[10,10,20,40,.20,.10]]),1:np.array([[11,10,20,40,.25,.12]])}
    rows,d=pool(current,near,0,100,100)
    assert len(rows)>=1 and all(r['support']==2 for r in rows)
    assert 0<=rows[0]['mu'][0]<=1 and 0<=rows[0]['mu'][1]<=1
    rows,d=pool(current,{-1:near[-1]},0,100,100)
    assert rows==[]

def test_output_only_emits_real_local_boxes_and_preserves_raw():
    raw=np.array([[0,0,10,10,.8]],float);box=np.array([20,20,10,20,.7],float)
    local={'product':[dict(box=box,scores={'adaptive_min':.9},seed=np.array([20,20,10,20]))],'mean':[]}
    out=output(raw,local,.4,'adaptive_min',.8)
    assert len(out)==2 and np.array_equal(out[0],raw[0]) and np.array_equal(out[1,:4],box[:4])
    assert len(output(raw,local,.4,'adaptive_min',.95))==1

def test_add_adaptive_scores_are_bounded_and_schedule_specific():
    seed=np.array([10.,10.,20.,40.]);q=dict(seed=seed,region=(0,0,60,80),mu=(.8,.7),support=2)
    box=np.array([10.,10.,20.,40.,.4])
    r1=dict(seed=seed,box=box,scores={'crop_only':.4});r2=dict(seed=seed,box=box,scores={'crop_only':.4})
    frame=dict(schedules={'product':[q],'mean':[q]},local={'product':[r1],'mean':[r2]})
    add_adaptive_local_scores([frame])
    for r in (r1,r2):
        assert all(0<=r['scores'][k]<=1 for k in ('adaptive_min','adaptive_product','adaptive_mean'))
