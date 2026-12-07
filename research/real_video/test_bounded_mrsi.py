import numpy as np
from run_bounded_mrsi import bounded,merge,parse_metro

def test_bounded():
    p=np.linspace(.01,.99,99)
    assert np.allclose(bounded(p,.5),p)
    assert np.all(bounded(p,0)<=p) and np.all(bounded(p,1)>=p)
    assert np.all(np.abs(bounded(p,1)-p)<=.25)
    assert np.all(np.diff(bounded(p,.8))>0)

def test_merge():
    a=np.array([[0,0,10,20,.8]])
    b=np.array([[0,0,10,20,.6],[50,30,20,20,.7]])
    p,c=merge(a,b)
    assert np.array_equal(p[0],a[0]) and len(p)==2 and np.allclose(c,[.6,0])

def test_labelme():
    import json
    a=dict(imageWidth=100,imageHeight=100,shapes=[dict(label='person',points=[[10,20],[30,50]],shape_type='rectangle'),dict(label='people',points=[[40,40],[50,60]],shape_type='rectangle')])
    g,n,s,st=parse_metro(json.dumps(a))
    assert np.array_equal(g[:,6],[1,0]) and np.allclose(g[0,2:6],[10,20,20,30])
