import numpy as np
import torch
from ultralytics import YOLO
from temporal_refinement_native import Native
from temporal_refinement import RefinementHead,context_plan,predict,MODES
from run_temporal_refinement import split_keys

def test_actual_native_forward_and_head():
    torch.set_num_threads(2)
    model=YOLO('yolov8s.yaml').model.float().eval()
    native=Native(model,128)
    ims=[np.zeros((96,128,3),np.uint8),np.full((96,128,3),80,np.uint8)]
    rr=[native.infer(im,i,dict(id=str(i))) for i,im in enumerate(ims)]
    assert len(rr[0]['boxes'])>0
    assert rr[0]['feat'].shape[1]==2*(128+256+512)
    for m in MODES:
        head=RefinementHead(rr[0]['feat'].shape[1],m)
        v=predict(head,rr,0,context_plan(rr,0,m=='spatial'))
        assert v.ndim==2 and v.shape[1]==5 and np.isfinite(v).all()
    native.verify_frozen()

def test_disjoint_selection():
    a=split_keys(range(1,601),True)
    assert len(a)==3 and len(set(k for q in a for k in q))==144
    assert len(split_keys(range(1,601),False))==2
