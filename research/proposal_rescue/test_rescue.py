import numpy as np
from rescue import anchors,features,aggregate_curve,pick

def test_coherent_bridge_vs_independent():
    base=np.array([[0,1,0,0,10,20],[2,2,0,0,10,20]],float)
    b=np.array([0,0,10,20],float);e=[(.4,3,1,3,b,'raw')]
    X=features(base,{1:np.array([[*b,.4]])},e)
    assert X[0,7]>.8 and X[0,13]==0 and X[0,14]>.8
    base[1,1]=1
    X=features(base,{1:np.array([[*b,.4]])},e)
    assert X[0,13]>.8 and np.isclose(X[0,14],0)

def test_aggregate_ties():
    data=[{'role':'test'},{'role':'test'}]
    c={(0,'x'):(np.array([.8,.6]),np.array([[0,0],[1,0],[1,1]])),(1,'x'):(np.array([.8]),np.array([[0,0],[0,1]]))}
    a=aggregate_curve(data,c,'x','test')
    assert a.tolist()==[[1.01,0,0],[.8,1,1],[.6,1,2]]
    assert pick(a,0)==(1.01,0,0) and pick(a,1)==(.8,1,1)
