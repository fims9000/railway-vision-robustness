import numpy as np
from object_gap_recheck import associate,recheck,accept,evidence,BASE,METHODS,MAX_CROPS

def empty():return np.empty((0,5))

def test_missing_frame_query_no_interpolated_detection():
    a=np.array([[20,30,10,20,.9]]);b=np.array([[24,30,10,20,.85]])
    q,s=associate(a,b,np.array([[22,30,10,20]]),np.array([[22,30,10,20]]),
        np.ones(1),np.ones(1),empty(),100,100)
    assert s['queries']==1
    im=np.zeros((100,100,3),np.uint8)
    r,v=recheck(im,q,lambda im,size:empty())
    assert v['rechecked']==1 and not r and not len(accept(empty(),r,.4,'product',.01))
    x,y,_,_=q[0]['region']
    r,v=recheck(im,q,lambda im,size:np.array([[22-x,30-y,10,20,.8]]))
    assert len(r)==1 and np.isclose(r[0]['scores']['product'],.9*.85*.8)
    np.testing.assert_allclose(accept(empty(),r,.4,'product',.5)[0,:4],[22,30,10,20])

def test_present_frame_and_bad_flow_no_query():
    a=np.array([[20,30,10,20,.9]])
    for current,quality in [(a,1),(empty(),.1)]:
        q,s=associate(a,a,a[:,:4],a[:,:4],np.array([quality]),np.ones(1),current,100,100)
        assert not q

def test_local_detection_unrelated_not_accepted():
    a=np.array([[20,30,10,20,.9]])
    q,s=associate(a,a,a[:,:4],a[:,:4],np.ones(1),np.ones(1),empty(),100,100)
    r,v=recheck(np.zeros((100,100,3),np.uint8),q,lambda im,size:np.array([[0,0,2,2,.99]]))
    assert not r

def test_one_to_one_budget_and_protect():
    a=np.array([[10+30*k,40,10,20,.9] for k in range(7)])
    q,s=associate(a,a,a[:,:4],a[:,:4],np.ones(7),np.ones(7),empty(),250,100)
    assert s['pairs']==7 and len(q)==MAX_CROPS
    raw=a[:1]
    local=[dict(box=raw[0],scores={m:.99 for m in METHODS})]
    np.testing.assert_array_equal(accept(raw,local,.4,'product',.1),raw)

def test_conjunction_not_confidence_boost():
    q=dict(left=.9,right=.85,geometry=.7)
    a=evidence(q,np.array([0,0,10,10,.6]),1.)
    assert np.isclose(a['product'],.3213) and a['product']<=a['minimum']<=a['mean']

def test_mot_diagnostic_json_scalars():
    import json
    from collections import Counter
    ids=np.array([1,2],dtype=np.int64)
    flags=np.array([True,False])
    c=Counter();c['count']+=sum(int(int(k) in {1} and v) for k,v in zip(ids,flags))
    assert json.loads(json.dumps(c))=={'count':1}
