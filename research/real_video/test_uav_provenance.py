import numpy as np,cv2
from run_uav_verified import provenance

def test_full_frame_resize_accepted_and_flip_rejected():
    # Smooth asymmetrical texture, exact resize/re-encoding control.
    y,x=np.mgrid[:256,:320].astype(np.float32)
    a=np.stack([120+80*np.sin(x/17)+30*np.cos(y/19),110+50*np.sin(y/13+x/31),100+65*np.cos(x/27+y/12)],axis=2).clip(0,255).astype(np.uint8)
    b=cv2.resize(a,(160,128),interpolation=cv2.INTER_AREA)
    assert provenance(a,b)['pass_check']
    assert not provenance(a,b[:,::-1])['pass_check']
    assert not provenance(a,b[10:-10,10:-10])['pass_check']
