import numpy as np
from fovea import coordinate,warp_content,unwarp_boxes,tiles,run_views,SIZE
from phase import letterbox

def test_map_monotone_boundaries():
    x=np.linspace(0,1280,1001);y=coordinate(x,1280)
    assert np.all(np.diff(y)>0) and np.allclose(y[[0,500,1000]],[0,640,1280])
    assert np.isclose((coordinate(641,1280)-coordinate(639,1280))/2,.6,atol=1e-5)

def test_box_mapping():
    im=np.zeros((100,200,3),np.uint8);c,m=letterbox(im,200)
    p=np.array([[80,80,40,40,.8]])
    q=unwarp_boxes(p,m)
    assert np.allclose(q[0,:4],[87.872,37.36,24.256,25.28])
    assert warp_content(c,m).shape==c.shape

def test_tiles_cover():
    im=np.zeros((100,200,3),np.uint8)
    a,b=tiles(im)
    assert a[0].shape==(100,111,3) or a[0].shape==(100,110,3)
    assert a[1]==0 and b[1]+b[0].shape[1]==200
    assert a[0].shape[1]>=b[1]

def test_detector_passes_empty():
    calls=[]
    def det(ims,size):
        calls.append((len(ims),size));return [np.empty((0,5)) for im in ims]
    p=run_views([np.zeros((64,96,3),np.uint8)],det)
    assert calls==[(1,1280),(1,1280),(1,1280),(2,896)]
    assert all(v[0].shape==(0,5) for v in p.values())
