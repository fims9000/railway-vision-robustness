import numpy as np
from cross_support import supported,prepare,gate
def test_support_monotonic_and_empty():
    a=np.array([[0,0,20,20,.2],[80,80,10,10,.2]])
    b=np.array([[0,0,20,20,.8]])
    assert np.allclose(supported(a,b,'agreement')[:,4],[.18,.1])
    assert np.allclose(supported(a,b,'bonus')[:,4],[.52,.2])
    assert np.allclose(supported(a,np.empty((0,5)),'agreement')[:,4],[.1,.1])
    assert np.array_equal(a[:,4],[.2,.2])
def test_preserve_and_dedup():
    a=np.array([[0,0,20,20,.8],[50,50,20,20,.2]])
    b=np.array([[0,0,20,20,.9],[50,50,20,20,.8]])
    p=gate(prepare(a,b,'bonus'),.1,.2)
    assert len(p)==2 and np.array_equal(p[0],a[0])
    assert np.allclose(p[1,:4],a[1,:4])
    assert len(gate(prepare(a,b,'agreement'),1.01,1.01))==1
