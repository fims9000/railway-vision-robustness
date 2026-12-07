import numpy as np
from intervals import bounds,adversarial_rows,attach,IntervalModel
from fusion import evidence
from scipy.special import logit

def test_bounds_reversed_conflict():
    S=np.zeros((3,4,17));S[:,:,14]=np.array([.1,.4,.7])[:,None]
    S[:,:,5]=np.array([.8,.5,.9])[:,None]
    lo,hi=bounds(S)
    assert np.allclose(lo[:,14],.7) and np.allclose(hi[:,14],.1)
    assert np.allclose(evidence(lo)[:,7],.3)

def test_exact_worst_loss():
    rng=np.random.default_rng(16);X=rng.random((200,17));y=(X[:,5]+X[:,6]>1).astype(int)
    S=np.stack([X,X.copy(),X.copy()]);S[1,:,5]*=.8;S[2,:,6]*=.8
    lo,hi=bounds(S);m=IntervalModel('choquet','lower').fit(X,y,lo,hi,True)
    l=m.model.predict(lo);h=m.model.predict(hi)
    assert np.all(l<=h+1e-10)
    p=m.model.predict(adversarial_rows(lo,hi,y));assert np.allclose(p,np.where(y==1,l,h))
    for a in S:
        s=m.model.predict(a);assert np.all(l<=s+1e-10) and np.all(s<=h+1e-10)
    # sample interior of the rectangle; nuisance covariates fixed
    z=.3*lo+.7*hi;s=m.model.predict(z)
    assert np.all(l<=s+1e-10) and np.all(s<=h+1e-10)

def test_no_anchors_empty():
    b={'X':np.zeros((1,17)), 'base':np.empty((0,6)), 'entries':[(.3,1,1,1,np.array([0,0,10,20]),'raw')]}
    attach(b);assert b['S'].shape==(3,1,17) and np.allclose(b['lo'],b['hi'])
