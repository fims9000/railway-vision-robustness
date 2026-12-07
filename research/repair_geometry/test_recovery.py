import numpy as np
from recovery import reconstruct,build,remaining_gt,curve,make_predictions,GEOM

def test_constant_motion():
    l=np.array([[0,0,0,10,20],[1,1,0,10,20]],float)
    r=np.array([[4,4,0,10,20],[5,5,0,10,20]],float)
    z=reconstruct(l,r,2)
    for k in GEOM:
        assert np.isfinite(z[k]).all() and (z[k][2:]>0).all()
        if k not in ('hold',):assert np.allclose(z[k],[2,0,10,20])

def test_no_split_no_duplicate():
    a=np.array([[0,7,0,0,10,20],[1,7,1,0,10,20],[4,7,4,0,10,20],[5,7,5,0,10,20]],float)
    c=build(a,{})
    assert len(c)==2 and all(r['id']==7 for r in c)
    entries=[(.9,0,2,7,c[0]['boxes']['linear'],'linear')]
    z,_=make_predictions(a,entries,.5)
    assert len(z)==5 and np.array_equal(a,z[:4]) and set(z[:,1])=={7}

def test_matching_no_double_count():
    b={'unmatched':{2:np.array([[2,0,10,20]],float)}}
    x=[(.9,0,2,7,np.array([2,0,10,20]),'linear'),(.8,1,2,8,np.array([2,0,10,20]),'linear')]
    r=curve(b,x)
    assert r[.5]==(1,1,2) and r[.85]==(1,0,1)
