import base64,json,cv2,numpy as np
from recover_metro_dimensions import resolve_annotation
def data(a,embed):
    ok,b=cv2.imencode('.png',a);assert ok
    h,w=a.shape[:2]
    return json.dumps(dict(imageWidth=w,imageHeight=h,imagePath='a.png',imageData=base64.b64encode(b).decode() if embed else None,shapes=[dict(label='person',shape_type='rectangle',points=[[10,10],[30,40]])]))
def test_recover_verified_full_frame():
    y,x=np.mgrid[:256,:320].astype(np.float32)
    a=np.stack([120+80*np.sin(x/17)+30*np.cos(y/19),110+50*np.sin(y/13+x/31),100+65*np.cos(x/27+y/12)],axis=2).clip(0,255).astype(np.uint8)
    b=cv2.resize(a,(160,128),interpolation=cv2.INTER_AREA)
    im,gt,m,s=resolve_annotation(data(a,True),b,'a.png')
    assert s=='verified_embedded' and np.array_equal(im,a) and np.allclose(gt[0,2:6],[10,10,20,30])
    assert resolve_annotation(data(a,False),b,'a.png')[3]=='no_embedded_image'
    assert resolve_annotation(data(a,True),b[:,::-1],'a.png')[3]=='image_correspondence_unverified'
