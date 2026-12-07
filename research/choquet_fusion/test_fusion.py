import numpy as np
from fusion import basis,mobius,Fusion
from itertools import combinations

def test_exact_mobius_and_normalization():
    rng=np.random.default_rng(42)
    a=rng.random((100,5));w=rng.random(25);w/=w.sum()
    m,I,s=mobius(w,5,'choquet')
    b=a@m+sum(I[i,j]*np.minimum(a[:,i],a[:,j]) for i,j in combinations(range(5),2))
    assert np.allclose(basis(a,'choquet')@w,b)
    assert np.isclose(basis(np.ones((1,5)),'choquet')@w,1)
    assert np.allclose(basis(np.zeros((1,5)),'choquet')@w,0)

def test_monotonicity():
    rng=np.random.default_rng(1)
    a=rng.random((500,8));b=np.minimum(a+rng.random(a.shape)*.2,1);w=rng.random(64);w/=w.sum()
    assert np.all(basis(a,'choquet')@w<=basis(b,'choquet')@w+1e-12)
    m,I,s=mobius(w,8,'choquet')
    assert np.all(m+np.minimum(I,0).sum(axis=1)>=-1e-12)

def test_additive_nested():
    rng=np.random.default_rng(3);a=rng.random((10,8));w=rng.random(8)
    assert np.allclose(basis(a,'choquet')@np.r_[w,np.zeros(56)],basis(a,'add')@w)

def test_fit_constraints():
    rng=np.random.default_rng(7);X=rng.random((300,17));y=(X[:,0]+X[:,13]>1).astype(int)
    m=Fusion().fit(X,y);assert np.all(m.w[:m.k]>=0)
    assert m.audit()['minimum_marginal']>=-1e-9
    assert np.isfinite(m.predict(X)).all()
