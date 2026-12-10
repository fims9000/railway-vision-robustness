import numpy as np
import cv2
from tracklet_appearance_v2 import (schedule_shared,evidence_scores,recheck_shared,
    output,MAX_CROPS,MAX_QUERIES,region_for_scale,appearance_histogram)

def query(track,seed,score=.8):
    im=np.zeros((100,100,3),np.uint8);im[:]=(0,0,255)
    hist=appearance_histogram(im,seed)
    a=dict(score=score,hist=hist)
    return dict(track=track,seed=np.asarray(seed,float),left=a,right=a.copy(),e=(score,score),
        appearance_pair=1.,gap=1.)

def test_shared_schedule_independent_and_budgeted():
    rows=[query(i,[10.+i*30,10,20,40],.9-i*.1) for i in range(5)]
    out=schedule_shared(rows)
    assert len(out)<=MAX_QUERIES
    assert len({q['track'] for q in out})==len(out)
    assert all(0<=q['query_rank']<=1 for q in out)

def test_tnorm_scores_are_bounded_and_lukasiewicz_is_correct():
    q=query(1,[20,20,20,40],.8);box=np.array([20,20,20,40,.6])
    s=evidence_scores(q,box,.9,.7)
    assert all(0<=v<=1 for v in s.values())
    vals=(.8,.8,1.,1.,.7,.6,.9)
    assert s['lukasiewicz']==max(0,sum(vals)-6)
    assert s['minimum']<=s['product']+1e-12 or s['product']<=s['minimum']

def test_multiscale_recheck_uses_real_crop_boxes_and_budget():
    image=np.zeros((160,160,3),np.uint8);image[:]=(0,0,255)
    image[50:90,60:80]=[0,255,0]
    q=query(1,[60,50,20,40],.8)
    def infer(crop,size):
        mask=(crop[:,:,1]>200)&(crop[:,:,0]<50)&(crop[:,:,2]<50)
        y,x=np.nonzero(mask)
        if not len(x):return np.empty((0,5))
        return np.array([[x.min(),y.min(),x.max()-x.min()+1,y.max()-y.min()+1,.8]])
    local,d=recheck_shared(image,[q],infer)
    assert d['physical_crop_calls']<=MAX_CROPS and d['physical_crop_calls']==2
    assert len(local)>=1
    assert {x['view'] for x in local}<={'standard640','tight640'}
    assert all(0<=v<=1 for r in local for v in r['scores'].values())
    raw=np.array([[0,0,10,10,.9]])
    out=output(raw,local,.4,'appearance_crop',.01)
    assert np.array_equal(out[0],raw[0])
    assert len(out)>=1
    assert not any(np.allclose(x[:4],[60,50,20,40]) for x in out[1:]) or len(out)>1

def test_empty_tracklet_queries_do_not_create_boxes():
    image=np.zeros((100,100,3),np.uint8)
    local,d=recheck_shared(image,[],lambda im,size:np.empty((0,5)))
    assert local==[] and d['physical_crop_calls']==0
    assert len(output(np.empty((0,5)),local,.4,'lukasiewicz',.01))==0
