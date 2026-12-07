import numpy as np
from phase import letterbox,transform,restore,fuse,pair

def test_integer_transform_and_inverse():
    im=np.zeros((80,160,3),np.uint8);im[10:30,40:60]=255
    a,m=letterbox(im,160)
    assert a.shape==(160,160,3)
    p=np.array([[40,50,20,20,.8]])
    assert np.allclose(restore(p,m,'raw',160)[0,:4],[40,10,20,20])
    z=transform(a,'phase4')
    assert np.array_equal(z[54:74,44:64],a[50:70,40:60])
    q=p.copy();q[:,:2]+=4
    assert np.allclose(restore(q,m,'phase4',160),restore(p,m,'raw',160))
    q=p.copy();q[:,0]=160-q[:,0]-q[:,2]
    assert np.allclose(restore(q,m,'flip',160),restore(p,m,'raw',160))

def test_fusion_and_missing():
    a=np.array([[10,10,20,30,.8],[100,10,20,30,.6]])
    b=np.array([[10,10,20,30,.4],[50,10,20,30,.7]])
    u,s,d=fuse(a,b)
    assert len(u)==3 and d['matched']==1 and d['extra']==1
    assert np.allclose(s['maximum'],[.8,.6,.7])
    assert np.allclose(s['mean'],[.6,.3,.35])
    assert np.allclose(s['agreement'],[.6,.3])
    empty=np.empty((0,5))
    u,s,d=fuse(empty,b)
    assert len(u)==2 and len(s['agreement'])==0 and np.allclose(s['mean'],b[:,4]/2)

def test_padding_and_one_to_one():
    im=np.zeros((80,160,3),np.uint8);_,m=letterbox(im,160)
    p=np.array([[20,0,10,10,.7],[20,35,10,15,.8]])
    r=restore(p,m,'raw',160)
    assert len(r)==1 and np.allclose(r[0,:4],[20,0,10,10])
    a=np.array([[0,0,10,10,.8],[1,0,10,10,.6]])
    assert len(pair(a,a[:1]))==1
