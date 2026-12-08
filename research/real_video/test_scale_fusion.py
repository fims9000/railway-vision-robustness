import numpy as np
from scale_fusion import fuse,pair,PIXELS
def test_compute_budget():
    assert PIXELS['proposed']<PIXELS['full1792']
    assert PIXELS['union']==PIXELS['uniform']==PIXELS['proposed']
def test_one_to_one_and_no_mutation():
    a=np.array([[0,0,10,20,.8],[50,50,5,10,.5]])
    b=np.array([[1,0,10,20,.6],[90,90,8,15,.7]])
    ac=a.copy();bc=b.copy()
    assert len(pair(a,b))==1
    v=fuse(a,b,1.,'proposed')
    assert len(v)==3 and ((v[:,4]>=.01)&(v[:,4]<=1)).all()
    np.testing.assert_array_equal(a,ac);np.testing.assert_array_equal(b,bc)
    # Smaller low-scale unmatched detection is discounted; high-only retained.
    assert np.isclose(v[v[:,0]==50,4][0],.5*10/32)
    assert np.isclose(v[v[:,0]==90,4][0],.7)
def test_small_box_geometry_favors_high_resolution():
    a=np.array([[0,0,10,16,.8]]);b=np.array([[2,0,10,16,.6]])
    u=fuse(a,b,1.,'uniform')[0];p=fuse(a,b,1.,'proposed')[0]
    assert p[0]>u[0] and p[0]<2
    assert p[4]>=b[0,4]
def test_empty_and_duplicate():
    empty=np.empty((0,5));b=np.array([[1,2,10,50,.8]])
    assert fuse(empty,empty,1.,'proposed').shape==(0,5)
    np.testing.assert_allclose(fuse(empty,b,1.,'proposed'),b)
    assert len(fuse(b,b,1.,'union'))==1
    assert len(fuse(b,b,1.,'proposed'))==1
