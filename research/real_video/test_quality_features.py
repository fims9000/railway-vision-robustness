import numpy as np
from quality_features import distribution_features,match_anchors,labels
from fit_quality import count,validate,fit,score,choose,GRID

def test_dfl_localization_uncertainty():
    x=np.zeros((2,4,16));x[1,:,5]=30.
    a=distribution_features(x)
    assert a.shape==(2,3) and np.isfinite(a).all()
    assert (a[0]>a[1]).all()

def test_anchor_subset():
    boxes=np.array([[0,0,10,10],[1,1,10,10],[30,30,10,10]],float)
    scores=np.zeros((3,80));scores[:,0]=[.8,.7,.9]
    p=np.column_stack((boxes[[2,0]],scores[[2,0],0]))
    idx,eligible=match_anchors(boxes,scores,np.ones(3,bool),p)
    assert idx.tolist()==[2,0] and eligible.tolist()==[0,1,2]

def test_match_and_count():
    gt=np.zeros((2,9));gt[:,2:6]=[[0,0,10,10],[20,20,10,10]]
    p=np.array([[0,0,10,10,.5],[1,1,10,10,.4],[22,22,10,10,.3],[90,90,10,10,.2]])
    y,e,c=labels(gt,p);r=dict(gt=2,score=p[:,4].tolist(),x=[[0]*13]*4,y=y,edges=e,category=c)
    validate(r,13)
    a=count(r,np.ones(4,bool));assert a['tp']==1 and a['fp']==3 and a['duplicate']==1 and a['localization']==1 and a['background']==1
    b=count(r,np.array([False,True,False,False]));assert b['tp']==1 and b['fp']==0

def test_fit_reopens_and_group_weighted():
    rows=[dict(group='a',x=[[0.]*13,[1.]*13],y=[0,1]),dict(group='b',x=[[0.1]*13,[.9]*13],y=[0,1])]
    m=fit(rows,13)
    s=score(rows[0],m)
    assert 0<s[0]<s[1]<1 and m['fit_groups']==['a','b']
