import cv2,numpy as np
from motion_infer import inference
def test_chunk_invariance(tmp_path):
    p=[]
    for k in range(9):
        im=np.zeros((80,100,3),np.uint8);im[20:40,20+k:40+k]=255
        f=tmp_path/f'{k:06}.png';assert cv2.imwrite(str(f),im);p.append(f)
    def det(frames,size):
        out=[]
        for im in frames:
            y,x=np.where(im[:,:,0]>128);out.append(np.array([[x.min(),y.min(),20,20,.8]]))
        return out
    a=inference(p,det,{},'raw',.5,chunk=3)
    b=inference(p,det,{},'raw',.5,chunk=20)
    assert a==b and len(a)==9 and all(len(x['detections'])==1 for x in a)
    # Verify a feature-dependent decision is invariant across overlapping chunks.
    class Model:
        def predict_proba(self,X):
            q=np.minimum(.99,.4+.4*X[:,8]+.2*X[:,9])
            return np.c_[1-q,q]
    a=inference(p,det,{'flow_lr':Model()},'flow_lr',.5,chunk=3)
    b=inference(p,det,{'flow_lr':Model()},'flow_lr',.5,chunk=20)
    assert a==b
