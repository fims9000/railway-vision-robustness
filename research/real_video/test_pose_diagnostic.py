import numpy as np
import torch
from pose_diagnostic import paired_capacity,person_tensor,eligibility,curve,GRID

def test_paired_capacity_not_monotone_in_single_branch():
    a=np.array([[1,0],[0,1],[0,0]],bool)
    b=np.array([[1,0],[0,0],[0,1]],bool)
    r=paired_capacity(a,b,np.ones(3,bool))
    assert (r['raw'],r['other'],r['union'],r['unique_other'],r['unique_raw'])==(2,2,3,1,1)
    assert paired_capacity(a,b,np.array([False,False,True]))['union_gain']==1

def test_competing_matches_are_not_extra_unique_gt():
    a=np.array([[1],[1]],bool);b=a.copy()
    r=paired_capacity(a,b,np.ones(2,bool))
    assert r['union_gain']==1 and r['unique_other']==0
    assert paired_capacity(np.empty((0,0),bool),np.empty((0,0),bool),np.empty(0,bool))['union']==0

def test_pose_native_class_tensor_does_not_treat_keypoints_as_classes():
    from ultralytics.utils.nms import non_max_suppression
    p=torch.zeros(1,56,2);p[0,:4,:]=torch.tensor([[20,80],[20,80],[10,10],[10,10]])
    p[0,4,:]=torch.tensor([.7,.005]);p[0,5:,:]=.99
    q=person_tensor(p,True)
    assert q.shape==(1,5,2)
    r=non_max_suppression(q.clone(),conf_thres=.01,iou_thres=.6,classes=[0],max_det=300)
    assert len(r[0])==1 and abs(float(r[0][0,4])-.7)<1e-6

def test_actual_pose_head_shape():
    from ultralytics import YOLO
    torch.set_num_threads(2)
    net=YOLO('yolov8s-pose.yaml',verbose=False).model.eval()
    with torch.inference_mode():p=net(torch.zeros(1,3,128,128))[0]
    assert person_tensor(p,True).shape[1]==5

def test_capacity_gate_requires_small_support_and_flip_control():
    def group(gain,flip,small):
        return {'pairs':{'0.01':{'0.5':{'pose':{'all':{'gt':100,'raw':80,'union_gain':gain},'small896':{'unique_other':small}},'flip':{'all':{'union_gain':flip}}}}}}
    groups={'a':group(3,1,2),'b':group(3,1,2)}
    assert eligibility(groups,group(6,2,4))['eligible']
    assert not eligibility(groups,group(6,6,4))['eligible']
    assert not eligibility(groups,group(6,2,2))['eligible']
