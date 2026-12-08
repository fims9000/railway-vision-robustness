import numpy as np,torch,pytest
from roi_verifier import geometry,roi_features,select,targets,fit_models,scores,DIM,FIT,TUNE,MODES,GRID
from roi_aggregate import choose_calibration

def test_features_and_padding():
    meta=(0,8,1.,1.,32,16)
    a=np.array([[0,0,10,10,.4]])
    b=np.array([[0,0,10,10,.8],[18,1,6,6,.2]])
    p,z=geometry(a,b,meta);assert p.shape==(3,5) and z.shape==(3,8)
    assert z[0,2]==.8 and z[0,3]==1
    maps=[torch.rand(1,c,8,8) for c in (8,16,32)]
    f=roi_features(maps,0,p,meta,32)
    assert f.shape==(3,DIM-8) and np.isfinite(f).all()
    assert np.array_equal(f,roi_features(maps,0,p,meta,32))
    assert roi_features(maps,0,p[:0],meta,32).shape==(0,DIM-8)

def test_bidirectional_and_matching_proxy():
    p=np.array([[0,0,20,20,.8],[50,50,20,20,.1],[51,51,20,20,.2]])
    gt=np.array([[0,0,50,50,20,20,1,1,1]])
    assert targets(p,gt).tolist()==[0,1,1]
    q=select(p,np.array([.1,.9,.8]),.5)
    assert len(q)==1 and np.array_equal(q[0,:4],p[1,:4])
    assert len(select(p,np.zeros(3),1.01))==0

def test_fitting_and_nested_scores():
    rng=np.random.default_rng(42);sh=[]
    for g in FIT:
        x=rng.normal(size=(20,DIM));y=np.arange(20)%2;x[:,0]+=2*y
        sh.append(dict(identity=dict(group=g,role='fit'),status='COMPLETE',features=x.tolist(),targets=y.tolist()))
    m=fit_models(sh);assert m['fit_candidates']==140
    r=dict(features=np.asarray(sh[0]['features']),boxes=np.ones((20,5)))
    s=scores(r,m['models']);assert all(v.shape==(20,) and np.isfinite(v).all() for v in s.values())

def test_calibration_rejects_group_regression_and_false_alarms():
    ss=[]
    for i,g in enumerate(TUNE):
        a={m:np.tile([1,0],(len(GRID),1)) for m in MODES}
        for v in a.values():v[-1]=[0,0]
        a['visual'][4]=[2,0]
        a['scores'][3]=[3,1 if i==0 else 0]
        a['geometry'][5]=[0 if i==0 else 3,0]
        ss.append(dict(identity=dict(group=g,role='tune',trained_sha='m'),status='COMPLETE',gt=3,counts={'raw':dict(tp=1,fp=0)},grid={k:v.tolist() for k,v in a.items()}))
    c=choose_calibration(ss,'m')
    assert c['selected']=='visual' and c['modes']['visual']['threshold']==GRID[4]
    assert not c['modes']['geometry']['eligible'] and not c['modes']['scores']['eligible']
    assert c['modes']['scores']['tp']==4
