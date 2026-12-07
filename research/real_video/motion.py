"""Motion-compensated evidence for rescoring actual high-resolution detections.
All outputs are existing image-detector boxes. No reference labels in this module.
"""
import numpy as np
import cv2
from visual import iou

MAX_W=480
RADIUS=2

def gray(im):
    h,w=im.shape[:2];s=min(1.,MAX_W/w)
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    size=(max(1,round(w*s)),max(1,round(h*s)))
    return cv2.resize(g,size),s

def optical_pair(a,b):
    # Dense DIS optical flow; pairs at both time directions.
    model=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    return model.calc(a,b,None),model.calc(b,a,None)

def project(p,forward,backward,scale):
    p=np.asarray(p,dtype=float).reshape(-1,4)
    if not len(p):return p.copy(),np.empty(0)
    h,w=forward.shape[:2];q=p.copy();qual=np.zeros(len(p))
    gx,gy=np.meshgrid(np.linspace(.2,.8,5),np.linspace(.2,.8,5))
    gx=gx.ravel();gy=gy.ravel()
    for k,b in enumerate(p):
        x=(b[0]+gx*b[2])*scale;y=(b[1]+gy*b[3])*scale
        inside=(x>=0)&(y>=0)&(x<w)&(y<h)
        if not inside.any():continue
        x=x[inside];y=y[inside];ix=np.clip(np.rint(x).astype(int),0,w-1);iy=np.clip(np.rint(y).astype(int),0,h-1)
        v=forward[iy,ix];xx=x+v[:,0];yy=y+v[:,1]
        ok=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)&np.isfinite(v).all(axis=1)
        if not ok.any():continue
        v=v[ok];jx=np.clip(np.rint(xx[ok]).astype(int),0,w-1);jy=np.clip(np.rint(yy[ok]).astype(int),0,h-1)
        err=np.linalg.norm(v+backward[jy,jx],axis=1)
        reliable=err<=1.5+.05*np.linalg.norm(v,axis=1)
        if not reliable.any():continue
        d=np.median(v[reliable],axis=0);spread=np.median(np.linalg.norm(v[reliable]-d,axis=1))
        q[k,:2]+=d/scale
        qual[k]=reliable.sum()/25*np.exp(-spread/3)
    return q,qual

def links(a,b,f=None,r=None,s=1.):
    # Symmetric overlap of projections. If motion estimation is unreliable,
    # fall back to a discounted static overlap rather than invent a detection.
    static=iou(a[:,:4],b[:,:4])
    if f is None:return static
    p,qp=project(a[:,:4],f,r,s);q,qq=project(b[:,:4],r,f,s)
    sim=np.sqrt(iou(p,b[:,:4])*iou(a[:,:4],q))
    conf=np.sqrt(qp[:,None]*qq[None,:])
    return np.clip(conf*sim+(1-conf)*.8*static,0,1)

def propagate(raw,edges):
    # Max-product-like path evidence over 1 and 2 consecutive links.
    # This is proposal coherence, not an assignment/identity guarantee.
    n=len(raw);left=[np.zeros((len(a),2)) for a in raw];right=[a.copy() for a in left]
    for t in range(1,n):
        e=edges[t-1];q=raw[t-1][:,4]
        left[t][:,0]=np.max(e*q[:,None],axis=0,initial=0)
        left[t][:,1]=np.max(e*np.sqrt(q*left[t-1][:,0])[:,None],axis=0,initial=0)
    for t in range(n-2,-1,-1):
        e=edges[t];q=raw[t+1][:,4]
        right[t][:,0]=np.max(e*q[None,:],axis=1,initial=0)
        right[t][:,1]=np.max(e*np.sqrt(q*right[t+1][:,0])[None,:],axis=1,initial=0)
    return [np.c_[l,r,np.minimum(l,r),np.maximum(l,r)] for l,r in zip(left,right)]

def features(frames,raw):
    assert len(frames)==len(raw)
    static=[];motion=[];g=[gray(im) for im in frames]
    for t in range(len(raw)-1):
        assert g[t][0].shape==g[t+1][0].shape
        a,b=raw[t],raw[t+1];static.append(links(a,b))
        if len(a) and len(b):
            f,r=optical_pair(g[t][0],g[t+1][0]);motion.append(links(a,b,f,r,g[t][1]))
        else:motion.append(static[-1].copy())
    st=propagate(raw,static);mo=propagate(raw,motion)
    rows=[];mapping=[]
    for t,p in enumerate(raw):
        if not len(p):continue
        h,w=frames[t].shape[:2];b=p[:,:4];same=iou(b,b);np.fill_diagonal(same,0)
        # Common single-frame evidence. Models get exactly the same geometry.
        spatial=np.c_[p[:,4],np.log(np.maximum(b[:,2]*b[:,3]/(w*h),1e-12)),np.log(np.maximum(b[:,2]/b[:,3],1e-8)),(b[:,0]+b[:,2]/2)/w,(b[:,1]+b[:,3]/2)/h,same.max(axis=1,initial=0),np.log1p((same>.1).sum(axis=1)),np.log1p(np.full(len(p),len(p)))]
        X=np.c_[spatial,st[t],mo[t]]
        assert np.isfinite(X).all()
        rows.append(X);mapping.extend((t,k) for k in range(len(p)))
    return np.vstack(rows) if rows else np.empty((0,24)),mapping
