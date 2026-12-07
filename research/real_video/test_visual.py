import numpy as np
from visual import iou,plan_crops,local_match,candidates,extract,temporal_features

def test_missing_box_needs_visual_detection():
    frames=[np.zeros((128,128,3),np.uint8) for _ in range(3)]
    def tracker(raw):return np.array([[0,1,30,30,20,40],[2,1,32,30,20,40]],float)
    def det(images,size):
        if size==640:return [np.array([[30,30,20,40,.8]]),np.empty((0,5)),np.array([[32,30,20,40,.8]])]
        return [np.empty((0,5)) for _ in images]
    raw,base,tr,rows,diag=extract(frames,det,tracker)
    assert diag['gap_crops']==1 and len(rows[1])==0 and len(base[0])==1

def test_new_local_box_from_gap():
    frames=[np.zeros((128,128,3),np.uint8) for _ in range(3)]
    def tracker(raw):return np.array([[0,1,30,30,20,40],[2,1,32,30,20,40]],float)
    def det(images,size):
        if size==640:return [np.array([[30,30,20,40,.8]]),np.empty((0,5)),np.array([[32,30,20,40,.8]])]
        return [np.array([[31,30,20,40,.7]]) for _ in images]
    raw,base,tr,rows,diag=extract(frames,det,tracker)
    assert len(rows[1])==1 and rows[1][0,8]==1 and rows[1][0,4]==0
    X,idx=temporal_features(raw,tr,rows,base)
    assert X.shape==(1,16) and X[0,12]>.8 and X[0,13]<1e-12

def test_weak_box_preserved_and_local_confirmed():
    p=np.array([[0,0,10,20,.8],[50,20,10,20,.1]],float)
    v=candidates(p,p[:1,:4],[(p[1,:4],0,(np.array([50,20,10,20,.9]),1.))])
    assert len(v)==1 and np.array_equal(v[0,:4],p[1,:4]) and v[0,5]==.9 and v[0,8]==0

def test_crop_budget_and_mapping():
    p=np.array([[i*20,20,10,20,.2] for i in range(10)])
    v=plan_crops(p,np.empty((0,4)),[],300,200)
    assert len(v)==4
    q=local_match(np.array([50,60,10,20]),np.array([[10,10,10,20,.8]]),(40,50,100,100))
    assert np.array_equal(q[0][:4],[50,60,10,20]) and q[1]==1.

def test_different_id_conflict():
    raw=[np.array([[10,10,20,30,.8]]),np.array([[10,10,20,30,.1]]),np.array([[10,10,20,30,.8]])]
    tr=np.array([[0,1,10,10,20,30],[2,2,10,10,20,30]],float)
    base=[p[p[:,4]>=.25,:4] for p in raw];rows=[candidates(p,b,[]) for p,b in zip(raw,base)]
    X,_=temporal_features(raw,tr,rows,base)
    assert X[0,11]==1 and X[0,12]==0 and X[0,13]==1
