"""Selective readout of current and motion-compensated YOLO features.

Both views use one frozen YOLO backbone and the original Detect head.
Protect confident original detections, use the temporally aggregated class
scores for ambiguous anchors, retain current anchor geometry when the
unmodified anchor already has substantial current-frame evidence.
"""
import time
from collections import Counter
import numpy as np
import torch
from temporal_features_fuzzy import TemporalDetector,SIZE,FLOW_SIZE,flow_gray,optical,fuse_level
from visual import iou

PROTECT=.65
GEOMETRY=.40
NMS=.60
CAP=300
METHODS=('raw','product','cosine','protected_product','selective_cosine','selective_product')

def selective_dense(raw,temporal):
    """Same native anchor identity, no matching across feature cells.
    Preserve all 80 class scores of the selected branch, and hence the
    original native class-winner rule. No independent person-score shortcut.
    """
    assert raw.shape==temporal.shape and raw.ndim==3 and raw.shape[1]==84
    person=(raw[:,4:5,:]>=raw[:,4:,:].amax(1,keepdim=True))
    strong=person&(raw[:,4:5,:]>=PROTECT)
    spatial=person&(raw[:,4:5,:]>=GEOMETRY)
    geometry=torch.where(spatial,raw[:,:4,:],temporal[:,:4,:])
    scores=torch.where(strong,raw[:,4:,:],temporal[:,4:,:])
    return torch.cat((geometry,scores),1)

def priority_merge(raw,candidates):
    """Preserve exact accepted strong raw boxes, even under secondary NMS.

    Candidate arrays are already native-NMS outputs in source xywh
    coordinates. Further suppress overlapping secondary candidates against
    retained strong raw boxes and accepted secondaries; cap stays 300.
    Strong protection applies at thresholds <= PROTECT, not all thresholds.
    """
    a=np.asarray(raw).reshape(-1,5);b=np.asarray(candidates).reshape(-1,5)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert len(a)<=CAP and len(b)<=CAP
    strong=a[a[:,4]>=PROTECT]
    out=list(strong.copy())
    for r in b[np.argsort(-b[:,4],kind='stable')]:
        if len(out)==CAP:break
        if not len(out) or iou(r[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<NMS:
            out.append(r.copy())
    return np.asarray(out,dtype=np.result_type(a.dtype,b.dtype)).reshape(-1,5)

class SelectiveDetector(TemporalDetector):
    """Same input size, motion estimator, raw evidence and branch fusion as v1."""
    @torch.inference_mode()
    def step(self,im):
        from phase import letterbox
        from dual_head import unpack
        from detail_detector import extract
        canvas,meta=letterbox(im,self.size)
        X=torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1)[None].float()/255.
        t=time.monotonic();features=extract(self.model,X)[1:]
        seconds={'backbone_neck':time.monotonic()-t}
        h=self.model.model[-1]
        t=time.monotonic();raw,levels=h(list(features))
        p=[v[:,64:65].sigmoid() for v in levels]
        pp={'raw':unpack(raw,[meta],self.size)[0]}
        seconds['raw_head']=time.monotonic()-t
        gray,mask=flow_gray(canvas,meta,self.flow_size)
        valid=torch.from_numpy(mask.astype(np.float32))[None,None]
        diag={};reused=False
        if self.previous is None or self.previous['shape']!=im.shape:
            pp.update({m:pp['raw'].copy() for m in METHODS[1:]})
        else:
            prev=self.previous
            t=time.monotonic();a=optical(gray,prev['gray'],mask,prev['mask'])
            seconds['flow']=time.monotonic()-t
            static=valid*prev['valid'];fused={m:[] for m in ('product','cosine')}
            t=time.monotonic()
            for cur,old,q,r in zip(features,prev['features'],p,prev['p']):
                v,d=fuse_level(cur,old,q,r,a,static)
                for m in fused:
                    fused[m].append(v[m])
                    diag.setdefault(m,Counter()).update(d[m])
            seconds['fusion']=time.monotonic()-t
            for m,fs in fused.items():
                t=time.monotonic();out=h(list(fs))[0]
                pp[m]=unpack(out,[meta],self.size)[0]
                seconds[m+'_head']=time.monotonic()-t
                t=time.monotonic()
                selected=unpack(selective_dense(raw,out),[meta],self.size)[0]
                pp['selective_'+m]=priority_merge(pp['raw'],selected)
                seconds['selective_'+m+'_readout']=time.monotonic()-t
                if m=='product':
                    t=time.monotonic();pp['protected_product']=priority_merge(pp['raw'],pp[m])
                    seconds['protected_readout']=time.monotonic()-t
            # Verify actual strong protection, not just unchanged dense logits.
            strong=pp['raw'][pp['raw'][:,4]>=PROTECT]
            for m in ('protected_product','selective_product','selective_cosine'):
                assert np.array_equal(pp[m][:len(strong)],strong)
                assert len(pp[m])<=CAP
            reused=True
        self.previous=dict(shape=im.shape,features=tuple(features),p=p,gray=gray,mask=mask,valid=valid)
        assert set(pp)==set(METHODS)
        return pp,meta,seconds,diag,reused
