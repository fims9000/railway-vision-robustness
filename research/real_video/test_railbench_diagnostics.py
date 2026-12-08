import numpy as np
from railbench_diagnostics import capacity,stages,dense_geometry,merge

def test_capacity_not_per_object_coverage():
    a=np.array([[True],[True]])
    assert a.any(1).sum()==2 and capacity(a)==1
    assert capacity(np.zeros((0,5),bool))==0
    assert capacity(np.zeros((3,0),bool))==0
    assert capacity([[1,1],[1,0]])==2

def test_all_five_nested_losses():
    # Six separate GTs; each stage removes exactly one capacity unit.
    gt=np.zeros((6,9));gt[:,2:6]=[[10+30*i,10,10,10] for i in range(6)]
    p=np.zeros((84,5),np.float32)
    p[:4]=np.array([[45+30*i,15,10,10] for i in range(5)]).T
    p[4]=[.001,.3,.3,.1,.7];p[5,1]=.9
    post=np.array([[130,10,10,10,.1],[160,10,10,10,.7]])
    x=stages(p,gt,post,(0,0,1,1,200,100),{'fixed':.25})['fixed']
    assert list(x['capacity'].values())==[5,4,3,2,1]
    assert set(x['losses'].values())=={1}
    assert x['size_coverage']['small_h32']['gt']==6

def test_tie_and_empty():
    p=np.zeros((84,1),np.float32);p[:4,0]=[5,5,10,10];p[4:6,0]=.5
    g=np.zeros((1,9));g[0,2:6]=[0,0,10,10]
    b=np.array([[0,0,10,10,.5]])
    x=stages(p,g,b,(0,0,1,1,100,100),{'x':.25})['x']
    assert x['capacity']['person_winner']==1
    y=stages(p,np.zeros((0,9)),b,(0,0,1,1,100,100),{'x':.25})['x']
    assert y['gt']==0 and sum(y['losses'].values())==0

def test_padding_and_merge():
    p=np.zeros((84,2),np.float32);p[:4]=[[5,25],[5,25],[8,8],[8,8]]
    b,v,s=dense_geometry(p,(10,10,1,1,100,100))
    assert v.tolist()==[False,True]
    assert merge({'a':{'b':2}},{'a':{'b':3},'c':1})=={'a':{'b':5},'c':1}
