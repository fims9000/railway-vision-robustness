import numpy as np
from motion import project,links,propagate,features

def test_forward_backward_translation():
    f=np.zeros((100,100,2),np.float32);f[:,:,0]=4;r=-f
    b=np.array([[20,20,20,20]],float);q,c=project(b,f,r,1)
    assert np.allclose(q,[[24,20,20,20]]) and np.allclose(c,1)
    a=np.c_[b,.8];z=np.c_[q,.8]
    assert links(a,z,f,r,1)[0,0]>.999 and links(a,z)[0,0]<.7

def test_reliability():
    f=np.zeros((100,100,2),np.float32);f[:,:,0]=10
    q,c=project(np.array([[20,20,20,20]],float),f,np.zeros_like(f),1)
    assert c[0]==0 and q[0,0]==20

def test_two_step_and_empty():
    a=np.array([[0,0,10,10,.81]])
    z=propagate([a,a,a,np.empty((0,5))],[np.ones((1,1)),np.ones((1,1)),np.empty((1,0))])
    assert np.allclose(z[2][0,:2],[.81,.81]) and z[2][0,2]==0 and z[3].shape==(0,8)

def test_feature_shape_and_no_boxes():
    im=np.zeros((80,100,3),np.uint8)
    X,m=features([im,im],[np.empty((0,5)),np.array([[10,10,20,30,.4]])])
    assert X.shape==(1,24) and m==[(1,0)]
