import numpy as np
from boundary_refinement import edge_variances,refine,xyxy,score_frame

def test_variance_stride_and_floor():
    a=np.zeros((3,4,16));a[1:,:,5]=30
    v=edge_variances(a,[8,8,16],2,1)
    assert np.all(v[0]>v[1]) and np.isfinite(v).all() and (v>0).all()
    np.testing.assert_allclose(v[2],4*v[1])
    assert np.isclose(v[1,1],4*v[1,0])

def test_precision_changes_geometry_not_score():
    b=np.array([[10,10,20,20],[12,10,20,20],[100,100,10,10]],float)
    s=np.zeros((3,80));s[:,0]=[.8,.7,.9]
    p=np.column_stack((b[[0,2]],s[[0,2],0]))
    v=np.ones((3,4));v[0]=100
    out,sup=refine(b,s,np.ones(3,bool),p,v,200,200)
    assert sup['with_support']==1
    assert 10<out['vote'][0,0]<out['dfl_vote'][0,0]<12
    for x in out.values():
        np.testing.assert_array_equal(x[:,4],p[:,4])
        np.testing.assert_array_equal(x[1],p[1])
    np.testing.assert_array_equal(out['raw'],p)

def test_no_cross_seed_support_and_empty():
    b=np.array([[10,10,20,20],[18,10,20,20]],float)
    s=np.zeros((2,80));s[:,0]=[.8,.7]
    p=np.column_stack((b,s[:,0]))
    out,sup=refine(b,s,np.ones(2,bool),p,np.ones((2,4)),100,100)
    assert sup['with_support']==0
    np.testing.assert_array_equal(out['dfl_vote'],p)
    q,sup=refine(b,s,np.ones(2,bool),np.empty((0,5)),np.ones((2,4)),100,100)
    assert q['dfl_vote'].shape==(0,5)

def test_localization_can_change_matching_without_candidate_change():
    g=np.zeros((1,9));g[0,2:6]=[10,10,20,20]
    a=np.array([[17,10,20,20,.8]])
    b=np.array([[15,10,20,20,.8]])
    from boundary_refinement import GRID
    q=score_frame(g,{'raw':a,'dfl_vote':b})
    i=GRID.index(.4)
    assert q['raw']['grid'][i]['tp']==0
    assert q['dfl_vote']['grid'][i]['tp']==1
    assert q['raw']['grid'][i]['fp']==1 and q['dfl_vote']['grid'][i]['fp']==0
