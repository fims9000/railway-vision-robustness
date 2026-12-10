import numpy as np
from recognition_ceiling import crop_region,guided_frame,box_iou,best_local

def test_crop_region_and_iou():
    b=[40,40,20,20]
    assert crop_region(b,100,100,2.5,96,1024)!=crop_region(b,100,100,1.5,64,1024)
    assert crop_region([-1,0,20,20],100,100,2.5,96,1024) is None
    assert box_iou(b,[[40,40,20,20],[0,0,5,5]]).tolist()==[1.0,0.0]

def test_no_visual_detection_is_not_oracle_success():
    im=np.zeros((100,100,3),np.uint8)
    d,p=guided_frame(im,np.empty((0,5)),[[40,40,20,20]],[False],lambda a,s:np.empty((0,5)))
    assert d["misses"]==1 and d["physical_crop_calls"]==3
    assert d["any_view_floor"]==d["new_geometry_floor"]==0

def test_real_pixels_and_coordinate_mapping():
    im=np.zeros((100,100,3),np.uint8);im[40:60,40:60]=255
    def infer(crop,size):
        y,x=np.nonzero(crop[:,:,0]>0)
        return np.array([[x.min(),y.min(),x.max()-x.min()+1,y.max()-y.min()+1,.8]]) if len(x) else np.empty((0,5))
    d,p=guided_frame(im,np.empty((0,5)),[[40,40,20,20]],[False],infer)
    assert all(len(v)==1 and np.allclose(v[0,:4],[40,40,20,20]) for v in p.values())
    assert d["any_view_floor"]==d["any_view_operating"]==d["new_geometry_floor"]==1
    assert d["physical_crop_calls"]==3

def test_selector_and_score_are_distinguished():
    region=(0,0,100,100);target=[40,40,20,20]
    p=np.array([[40,40,20,20,.8],[40,40,20,20,.2]])
    b,s=best_local(target,region,p)
    assert b[4]==.8 and s==1.
    im=np.zeros((100,100,3),np.uint8)
    d,_=guided_frame(im,np.empty((0,5)),[target],[False],lambda a,size:p)
    assert d["standard640_any_floor"]==1
    assert d["standard640_chosen_operating"]==1


def test_subfloor_geometry_is_not_confused_with_no_candidate():
    im=np.zeros((100,100,3),np.uint8)
    def infer(crop,size):return np.array([[38.,38.,20.,20.,.005]])
    d,p=guided_frame(im,np.empty((0,5)),[[40,40,20,20]],[False],infer)
    assert d["standard640_best_any_iou_sum"]==1.0
    assert d["standard640_any_floor"]==0
    assert d["standard640_geometry_only"]==1
