"""Causal fuzzy-gated feature aggregation BEFORE frozen YOLOv8s Detect.

No generated boxes, no tracking, no weight changes, no recurrent aggregation.
Each current frame uses its own raw features and one previous raw frame.
"""
import cv2,numpy as np,torch
from torch.nn import functional as F
from collections import Counter

SIZE=1792
FLOW_SIZE=896
METHODS=('raw','mean','flow_mean','cosine','product','fuzzy_min')
GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)

def ramp(x,lo,hi):return ((x-lo)/(hi-lo)).clamp(0,1)

def flow_gray(canvas,meta,dim=FLOW_SIZE):
    gray=cv2.resize(cv2.cvtColor(canvas,cv2.COLOR_BGR2GRAY),(dim,dim),interpolation=cv2.INTER_AREA)
    x,y,sx,sy,w,h=meta;mask=np.zeros(canvas.shape[:2],np.uint8)
    mask[y:y+round(h*sy),x:x+round(w*sx)]=1
    mask=cv2.resize(mask.astype(np.float32),(dim,dim),interpolation=cv2.INTER_AREA)>=.99
    return gray,mask

def alignment(current,previous,forward,reverse,cmask,pmask):
    """Flow is current->previous, checked by previous->current.
    Distances in flow-raster pixels; photometric disagreement in [0,1].
    """
    h,w=current.shape
    assert previous.shape==(h,w) and forward.shape==reverse.shape==(h,w,2)
    assert np.isfinite(forward).all() and np.isfinite(reverse).all()
    y,x=np.mgrid[:h,:w].astype(np.float32)
    xx=x+forward[:,:,0];yy=y+forward[:,:,1]
    remap=lambda a:cv2.remap(a,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    valid=cmask&(xx>=0)&(xx<=w-1)&(yy>=0)&(yy<=h-1)&(remap(pmask.astype(np.float32))>=.99)
    err=np.linalg.norm(forward+remap(reverse),axis=2)
    photo=np.abs(current.astype(np.float32)-remap(previous.astype(np.float32)))/255.
    a=np.minimum(np.exp(-err/2.),np.exp(-photo/.12))*valid
    # Pixel-center convention compatible with align_corners=False.
    grid=np.stack((2*(xx+.5)/w-1,2*(yy+.5)/h-1),axis=-1).astype(np.float32)
    return torch.from_numpy(grid)[None],torch.from_numpy(a.astype(np.float32))[None,None],torch.from_numpy(valid.astype(np.float32))[None,None]

def optical(current,previous,cmask,pmask):
    a=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    forward=a.calc(current,previous,None)
    b=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    reverse=b.calc(previous,current,None)
    return alignment(current,previous,forward,reverse,cmask,pmask)

def level_alignment(grid,quality,valid,shape):
    # Interpolate normalized flow coordinates at each feature cell center.
    g=F.interpolate(grid.permute(0,3,1,2),size=shape,mode='bilinear',align_corners=False).permute(0,2,3,1)
    q=F.interpolate(quality,size=shape,mode='area')
    v=(F.interpolate(valid,size=shape,mode='area')>=.99).float()
    # Full interpolation neighborhood must lie inside previous feature map.
    h,w=shape
    v=v*((g[...,0].abs()<=1-1/w+1e-6)&(g[...,1].abs()<=1-1/h+1e-6))[:,None]
    return g,q*v,v

def warp(x,g):return F.grid_sample(x,g,mode='bilinear',padding_mode='zeros',align_corners=False)

def memberships(cur,old,p,oldp,alignment_quality,valid):
    cos=F.cosine_similarity(cur,old,dim=1,eps=1e-8)[:,None].clamp(0,1)
    # Neighborhood reduces sensitivity to subcell phase, not object size.
    p=F.max_pool2d(p,3,1,1);oldp=F.max_pool2d(oldp,3,1,1)
    prior=ramp(oldp,.01,.40)
    need=1-ramp(p,.25,.75)
    return cos,prior,need,alignment_quality*valid

def fuse_level(cur,prev,p,prevp,alignment_pack,static_valid):
    grid,quality,valid=level_alignment(*alignment_pack,cur.shape[-2:])
    old=warp(prev,grid);oldp=warp(prevp,grid)
    cos,prior,need,align=memberships(cur,old,p,oldp,quality,valid)
    # Classical normalized exp(cos-1) weight (current self-similarity=1).
    # All compensated variants share the same geometric validity mask.
    weights={
        'mean':(F.interpolate(static_valid,size=cur.shape[-2:],mode='area')>=.99).float(),
        'flow_mean':valid,
        'cosine':torch.exp(cos-1)*valid,
        'product':cos*prior*need*align,
        'fuzzy_min':torch.minimum(torch.minimum(cos,prior),torch.minimum(need,align)),
    }
    out={'raw':cur}
    for m,w in weights.items():
        assert w.shape==p.shape and bool(((w>=0)&(w<=1)).all())
        v=prev if m=='mean' else old
        # Exact identity when temporal evidence is zero.
        out[m]=cur+(w/(1+w))*(v-cur)
    diag={m:{'sum_weight':float(w.sum()),'cells':w.numel(),'positive':int((w>0).sum())} for m,w in weights.items()}
    return out,diag

class TemporalDetector:
    def __init__(self,model,size=SIZE,flow_size=FLOW_SIZE):
        self.model=model.eval();self.size=size;self.flow_size=flow_size
        assert list(map(int,model.model[-1].stride))==[8,16,32]
        assert model.model[-1].nc==80 and model.model[-1].reg_max==16
        for p in model.parameters():p.requires_grad_(False)
        self.reset()
    def reset(self):
        self.previous=None
    @torch.inference_mode()
    def step(self,im):
        from phase import letterbox
        from dual_head import unpack
        from detail_detector import extract
        import time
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
            static=valid*prev['valid'];fused={m:[] for m in METHODS[1:]}
            t=time.monotonic()
            for cur,old,q,r in zip(features,prev['features'],p,prev['p']):
                v,d=fuse_level(cur,old,q,r,a,static)
                for m in METHODS[1:]:fused[m].append(v[m])
                for m,x in d.items():
                    z=diag.setdefault(m,Counter());z.update(x)
            seconds['shared_fusion']=time.monotonic()-t
            for m,fs in fused.items():
                t=time.monotonic();out=h(list(fs))[0]
                pp[m]=unpack(out,[meta],self.size)[0];seconds[m+'_head']=time.monotonic()-t
            reused=True
        self.previous=dict(shape=im.shape,features=tuple(features),p=p,gray=gray,mask=mask,valid=valid)
        assert set(pp)==set(METHODS)
        return pp,meta,seconds,diag,reused
