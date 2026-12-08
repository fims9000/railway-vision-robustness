import numpy as np
from scale_diagnostic import tile_windows,global_nms,geometry_capacity,PIXELS
def test_tiles_cover():
    w=1919;h=1081
    wins=tile_windows(w,h)
    cover=np.zeros((h,w),np.uint8)
    for x,y,x2,y2 in wins:cover[y:y2,x:x2]+=1
    assert cover.min()==1 and cover.max()==4
    assert PIXELS['tile896']==PIXELS['full1792']
def test_global_merge():
    windows=[(0,0,100,100),(50,0,150,100)]
    p=[np.array([[60,10,10,20,.8]]),np.array([[10,10,10,20,.9],[50,50,10,10,.5]])]
    a=global_nms(p,windows)
    np.testing.assert_allclose(a,[[60,10,10,20,.9],[100,50,10,10,.5]])
def test_capacity_union():
    gt=np.zeros((1,9));gt[0,2:6]=[10,10,10,10]
    a=(np.array([[10,10,10,10]]),np.array([True]),np.array([True]))
    b=(np.array([[10,10,10,10]]),np.array([False]),np.array([False]))
    r=geometry_capacity(gt,[a,b],np.array([[10,10,10,10,.8]]),1)
    assert set(r['capacity'].values())=={1}
