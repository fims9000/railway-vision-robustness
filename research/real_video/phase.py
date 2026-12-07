"""Exact detector-input translations; inverse mapping and two-view fusion.
No learned weights, annotations, or temporal context in this module.
"""
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from visual import iou,clip_boxes

SIZE=1280
VIEWS=('raw','flip','phase4','aligned32')

def letterbox(im,size=SIZE):
    h,w=im.shape[:2];s=min(size/w,size/h)
    nw=max(1,round(w*s));nh=max(1,round(h*s))
    x=(size-nw)//2;y=(size-nh)//2
    canvas=np.full((size,size,3),114,dtype=np.uint8)
    canvas[y:y+nh,x:x+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)
    return canvas,(x,y,nw/w,nh/h,w,h)

def transform(canvas,view):
    if view=='raw':return canvas.copy()
    if view=='flip':return np.ascontiguousarray(canvas[:,::-1])
    d={'phase4':4,'aligned32':32}[view]
    # Integer input-pixel translation after letterbox: no interpolating resample.
    return cv2.warpAffine(canvas,np.float32([[1,0,d],[0,1,d]]),(canvas.shape[1],canvas.shape[0]),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))

def restore(p,meta,view,size=SIZE):
    p=np.asarray(p,dtype=float).reshape(-1,5).copy()
    if view=='flip':p[:,0]=size-p[:,0]-p[:,2]
    elif view!='raw':p[:,:2]-={'phase4':4,'aligned32':32}[view]
    x,y,sx,sy,w,h=meta
    p[:,0]=(p[:,0]-x)/sx;p[:,1]=(p[:,1]-y)/sy
    p[:,2]/=sx;p[:,3]/=sy
    # Reject padding-only detections; clip partially visible boxes uniformly.
    return clip_boxes(p,w,h)

def pair(a,b):
    # One-to-one maximum-cardinality correspondence (IoU>=.5), then IoU.
    sim=iou(a[:,:4],b[:,:4]);ok=sim>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    return [(int(x),int(y),float(sim[x,y])) for x,y in zip(i,j) if ok[x,y]]

def fuse(a,b):
    # Preserve the original geometry for matched boxes. A second-view-only
    # box is eligible only when it does not duplicate any original proposal.
    # All score variants share the same union geometry.
    matches=pair(a,b);used={j for i,j,s in matches};q=np.zeros(len(a));overlap=np.zeros(len(a))
    for i,j,s in matches:q[i]=b[j,4];overlap[i]=s
    extra=b[[j for j in range(len(b)) if j not in used and iou(b[j,:4],a[:,:4]).max(initial=0)<.5]]
    union=np.vstack([a,extra])
    p=np.r_[a[:,4],np.zeros(len(extra))];r=np.r_[q,extra[:,4]]
    # Missing view support is zero by convention, not a posterior probability.
    return union,dict(maximum=np.maximum(p,r),mean=(p+r)/2,agreement=(a[:,4]+q*overlap)/2),dict(matched=len(matches),original=len(a),extra=len(extra),support=q,overlap=overlap)

def run_views(frames,detect):
    pairs=[letterbox(im) for im in frames]
    results={}
    for v in VIEWS:
        z=detect([transform(a,v) for a,_ in pairs],SIZE)
        assert len(z)==len(frames)
        results[v]=[restore(p,m,v) for p,(_,m) in zip(z,pairs)]
    return results

def build_sets(views):
    raw=views['raw'];sets={'raw':(raw,[a[:,4] for a in raw])};stats={}
    for name in VIEWS[1:]:
        union=[];maxs=[];means=[];agree=[];ss=[]
        for a,b in zip(raw,views[name]):
            p,q,s=fuse(a,b)
            union.append(p);maxs.append(q['maximum']);means.append(q['mean']);agree.append(q['agreement']);ss.append(s)
        sets[name+'_max']=(union,maxs)
        sets[name+'_mean']=(union,means)
        sets[name+'_agreement']=(raw,agree)
        stats[name]=ss
    return sets,stats
