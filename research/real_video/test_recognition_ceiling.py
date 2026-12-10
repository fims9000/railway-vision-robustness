import numpy as np
from recognition_ceiling import crop_region,guided_frame

def test_crop_region():
    b=[40,40,20,20]
    assert crop_region(b,100,100,2.5,96,1024)!=crop_region(b,100,100,1.5,64,1024)
    assert crop_region([-1,0,20,20],100,100,2.5,96,1024) is None

def test_exact_location_probe_is_not_a_prediction():
    im=np.zeros((100,100,3),np.uint8)
    d,p=guided_frame(im,np.empty((0,5)),[[40,40,20,20]],[False],lambda a,s:np.empty((0,5)))
    assert d["misses"]==1 and d["physical_crop_calls"]==3
    assert sum(d[k+"_any_floor"] for k in p)==0

def test_real_pixels_and_coordinate_mapping():
    im=np.zeros((100,100,3),np.uint8);im[40:60,40:60]=255
    def infer(crop,size):
        y,x=np.nonzero(crop[:,:,0]>0)
        return np.array([[x.min(),y.min(),x.max()-x.min()+1,y.max()-y.min()+1,.8]]) if len(x) else np.empty((0,5))
    d,p=guided_frame(im,np.empty((0,5)),[[40,40,20,20]],[False],infer)
    assert all(len(v)==1 and np.allclose(v[0,:4],[40,40,20,20]) for v in p.values())
