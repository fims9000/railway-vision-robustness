import numpy as np
import cv2
from tracklet_appearance_tnorm import appearance_histogram,appearance_similarity,gap_proposals,output

def test_histogram_similarity_identity_and_difference():
    a=np.zeros((80,40,3),np.uint8);a[:]=(0,0,255)
    b=a.copy();c=np.zeros_like(a);c[:]=(255,0,0)
    ha=appearance_histogram(a,[0,0,40,80]);hb=appearance_histogram(b,[0,0,40,80]);hc=appearance_histogram(c,[0,0,40,80])
    assert abs(appearance_similarity(ha,hb)-1)<1e-8
    assert appearance_similarity(ha,hc)<.1

def test_tracklet_gap_proposals_require_same_track_and_missing_frame():
    im=np.zeros((200,200,3),np.uint8);ims=[im.copy() for _ in range(3)]
    hist=appearance_histogram(im,[40,40,20,40])
    tracks=[dict(frame=0,track=7,box=np.array([40.,40.,20.,40.]),score=.8,hist=hist),
            dict(frame=2,track=7,box=np.array([44.,40.,20.,40.]),score=.7,hist=hist)]
    raw=[np.empty((0,5)) for _ in range(3)]
    p=gap_proposals(ims,raw,tracks)
    assert len(p[1])==1
    q=p[1][0]
    assert q['track']==7 and q['e']==(.8,.7) and q['appearance_pair']>.99
    assert np.allclose(q['seed'],[42,40,20,40])
    # A confident current-frame detection suppresses a duplicate query.
    raw[1]=np.array([[42,40,20,40,.9]])
    assert gap_proposals(ims,raw,tracks)[1]==[]

def test_gap_and_appearance_are_tnorm_operands():
    im=np.zeros((200,200,3),np.uint8);ims=[im.copy() for _ in range(8)]
    hist=appearance_histogram(im,[40,40,20,40])
    tracks=[dict(frame=0,track=1,box=np.array([40.,40.,20.,40.]),score=.8,hist=hist),
            dict(frame=7,track=1,box=np.array([47.,40.,20.,40.]),score=.8,hist=hist)]
    raw=[np.empty((0,5)) for _ in ims]
    p=gap_proposals(ims,raw,tracks)
    assert all(not x for x in p)  # gap > 6 is out of the locked temporal window
    raw=[np.empty((0,5)) for _ in range(3)]
    tracks[1]['frame']=2
    q=gap_proposals(ims[:3],raw,tracks)[1][0]
    assert q['product']<=q['min_score']<=1


def test_duplicate_tracker_ids_keep_strongest_observation_per_frame():
    from tracklet_appearance_tnorm import dedupe_track_observations
    rows=[
        dict(frame=2,track=7,score=.7,association_iou=.8,box=np.array([1,1,10,20])),
        dict(frame=2,track=7,score=.9,association_iou=.6,box=np.array([2,1,10,20])),
        dict(frame=2,track=8,score=.4,association_iou=.9,box=np.array([30,1,10,20])),
        dict(frame=3,track=7,score=.5,association_iou=.7,box=np.array([3,1,10,20])),
    ]
    out=dedupe_track_observations(rows)
    assert [(r['frame'],r['track']) for r in out]==[(2,7),(2,8),(3,7)]
    assert out[0]['score']==.7 and out[0]['association_iou']==.8
