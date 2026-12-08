import numpy as np
from audit_fit_labels import consensus,mining_overlap

def test_consensus_excludes_annotated_and_unpaired():
    a=np.array([[0,0,10,10,.99],[30,30,10,10,.8],[50,50,10,10,.99]])
    b=np.array([[0,0,10,10,.99],[31,31,10,10,.85]])
    gt=np.zeros((1,9));gt[0,2:6]=[0,0,10,10]
    p,na,nb=consensus(a,b,gt,.75)
    assert (len(p),na,nb)==(1,2,1)
    h,n=mining_overlap(np.array([[30,30,10,10],[0,0,10,10]]),[0,1],p)
    assert (h,n)==(1,1)

def test_empty_and_one_to_one():
    a=np.array([[0,0,10,10,.8],[1,1,10,10,.9]])
    b=np.array([[0,0,10,10,.9]])
    gt=np.zeros((0,9))
    p,na,nb=consensus(a,b,gt,.5)
    assert len(p)==1 and na==2 and nb==1
    assert consensus(a,b,gt,1.)[0]==[]
    assert mining_overlap(a[:,:4],[],p)==(0,0)
