import json
import numpy as np
from object_window_recheck import pool,schedule,recheck,output,MAX_CROPS,METHODS,projections

def raw():return np.empty((0,5))
def one(x=20,p=.1,q=1.):return np.array([[x,30,10,20,p,q]],float)

def test_two_weak_observations_same_side_trigger_recheck():
    rows,d=pool(raw(),{0:one(),1:one(p=.2)},2,100,100)
    assert rows and d['supported']==2 and all(r['support']==2 and not r['both_sides'] for r in rows)
    q=schedule(rows,'product')[0]
    assert np.isclose(q['product'],.1*.2*np.exp(-.1))
    x,y,_,_=q['region'];im=np.zeros((100,100,3),np.uint8)
    s,o,d=recheck(im,rows,lambda crop,size:np.array([[20-x,30-y,10,20,.8]]))
    assert d['physical_crop_calls']==1 and d['product_returned']==1
    assert np.isclose(o['product'][0]['scores']['product'],q['product']*.8)
    np.testing.assert_allclose(output(raw(),o['product'],.4,'product',.001)[0,:4],[20,30,10,20])

def test_no_support_or_current_already_detected():
    assert not pool(raw(),{0:one()},1,100,100)[0]
    assert not pool(raw(),{0:one(),2:one(x=70)},1,100,100)[0]
    assert not pool(np.array([[20,30,10,20,.7]]),{0:one(),2:one()},1,100,100)[0]

def test_distinct_frames_not_duplicate_boxes():
    assert not pool(raw(),{0:np.vstack([one(),one(p=.9)])},1,100,100)[0]

def test_no_visual_hit_no_output_and_json():
    rows,_=pool(raw(),{0:one(),2:one()},1,100,100)
    s,o,d=recheck(np.zeros((100,100,3),np.uint8),rows,lambda crop,size:raw())
    assert d['physical_crop_calls']==1 and not o['product']
    assert json.loads(json.dumps(d))==d
    assert not len(output(raw(),o['product'],.4,'product',.00001))

def test_same_budget_different_order():
    rows=[dict(id=k,seed=np.array([k*40.,0,10,20]),product=(10-k)/100,mean=(k+1)/20,support=2) for k in range(10)]
    a=schedule(rows,'product');b=schedule(rows,'mean')
    assert len(a)==len(b)==MAX_CROPS
    assert [r['id'] for r in a]==[0,1,2,3] and [r['id'] for r in b]==[9,8,7,6]

def test_real_flow_projection_stationary_image():
    import cv2
    cv2.setNumThreads(1)
    rng=np.random.default_rng(42);im=rng.integers(0,256,(100,140,3),dtype=np.uint8)
    p=np.array([[30,20,20,40,.2]])
    a=projections([im.copy() for _ in range(3)],[p,raw(),p])
    assert len(a[1][0])==len(a[1][2])==1
    q,_=pool(raw(),a[1],1,140,100)
    assert q and q[0]['both_sides']
