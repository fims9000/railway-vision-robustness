import numpy as np,torch
from ultralytics import YOLO
from architecture_screen import make_model
from dual_head import single_forward
from neck_transfer import *

def test_prefix_and_equivalence():
    torch.set_num_threads(1)
    a=YOLO('yolov8n.yaml',verbose=False).model.float().eval()
    b,_=make_model(a,'neck_head')
    with torch.no_grad():next(b.model[12].parameters()).add_(.01)
    verify_prefix(a,b)
    x=torch.rand(2,3,128,128)
    p,q=shared_neck(a,b,x)
    torch.testing.assert_close(p,single_forward(a,x),rtol=1e-5,atol=1e-5)
    torch.testing.assert_close(q,single_forward(b,x),rtol=1e-5,atol=1e-5)

def test_context_and_grid():
    raw=np.array([[0,0,20,20,.8]])
    neck=np.array([[30,30,20,20,.4]])
    gt=np.array([[0,0,0,0,20,20,1,1,1],[0,0,30,30,20,20,1,1,1.]])
    c=image_context(np.full((32,32,3),255,np.uint8))
    assert np.isclose(c[0],1) and np.isclose(c[1],-1)
    a,b=grid_counts(gt,raw,neck,c)
    assert a[GRID.index(.3)].tolist()==[1,0]
    assert b[0,RAW_GRID.index(.25),GRID.index(.3)].tolist()==[2,0]
    assert b[0,RAW_GRID.index(.25),-1].tolist()==[1,0]
    assert adjusted(neck,c,'light+')[0,4]>neck[0,4]

def test_groupwise_fallback_and_pooled():
    ss=[]
    for i,g in enumerate(TUNE):
        a=np.tile([0,0],(len(GRID),1))
        a[0]=[0 if i==0 else 4,0]
        b=np.tile([1,0],(len(MODES),len(RAW_GRID),len(GRID),1))
        b[0,0,0]=[2,0]
        ss.append(dict(identity=dict(group=g,role='tune',training_sha=TRAINING_SHA),status='COMPLETE',raw25=dict(tp=1,fp=0),single=a.tolist(),pair=b.tolist(),ids=['x'],done={'x':'scored'}))
    p=calibrate(ss)
    assert p['methods']['single_pooled']['tp']==12 and not p['methods']['single_pooled']['eligible']
    assert p['selected']=='paired_global' and p['methods']['paired_global']['tp']==8
