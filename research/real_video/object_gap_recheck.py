"""Object-level temporal conjunction followed by real-image local recheck.

Offline three-frame window, one-to-one endpoint association. A projected
box is a search region ONLY. It is never emitted as a detection. No GT in
association, crop planning, confidence aggregation or output selection.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from visual import iou,clip_boxes
from motion import project,optical_pair

BASE=.40
BASES=(.40,.50)
GRID=(.001,.005,.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)
METHODS=('crop_only','mean','minimum','product')
MAX_CROPS=4
CROP_INPUT=640
PAIR_IOU=.30
FLOW_QUALITY=.40
MISSING_IOU=.30
CROP_IOU=.30
NMS=.50
CAP=300

def gray(im):
    import cv2
    h,w=im.shape[:2];s=min(1.,896/w)
    return cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(max(1,round(w*s)),max(1,round(h*s)))),s

def projected(im,middle,b):
    if not len(b):return np.empty((0,4)),np.empty(0)
    a,s=gray(im);c,r=gray(middle);assert a.shape==c.shape and s==r
    f,v=optical_pair(a,c)
    return project(b,f,v,s)

def associate(left,right,pl,pr,ql,qr,current,w,h):
    """Match only actual confident endpoint detections, projected to t."""
    sim=iou(pl,pr)
    good=(sim>=PAIR_IOU)&(ql[:,None]>=FLOW_QUALITY)&(qr[None,:]>=FLOW_QUALITY)
    i,j=linear_sum_assignment(-good.astype(float)*(1000+sim))
    rows=[];stats=dict(pairs=int(good[i,j].sum()),gaps=0,invalid=0,duplicate=0,budget_skipped=0)
    base=current[current[:,4]>=BASE]
    for a,b in zip(i,j):
        if not good[a,b]:continue
        # The average is a proposal region, not an interpolated output.
        g=float(sim[a,b]*np.sqrt(ql[a]*qr[b]))
        seed=clip_boxes(np.r_[(pl[a]+pr[b])/2,1.][None],w,h)
        if not len(seed):stats['invalid']+=1;continue
        z=seed[0,:4]
        if iou(z,base[:,:4]).max(initial=0)>=MISSING_IOU:continue
        stats['gaps']+=1
        rows.append(dict(seed=z,left=float(left[a,4]),right=float(right[b,4]),geometry=g,endpoint=(int(a),int(b))))
    # Shared ROI budget independent of acceptance rule. Geometry first;
    # deterministic tie-break. All four methods see exactly the same crops.
    rows.sort(key=lambda x:(-x['geometry'],x['endpoint']))
    queries=[]
    for r in rows:
        if any(iou(r['seed'],q['seed'])[0,0]>=NMS for q in queries):
            stats['duplicate']+=1;continue
        if len(queries)>=MAX_CROPS:stats['budget_skipped']+=1;continue
        x,y,bw,bh=r['seed'];cx=x+bw/2;cy=y+bh/2
        side=float(np.clip(2.5*max(bw,bh),96,1024))
        a=max(0,int(np.floor(cx-side/2)));b=max(0,int(np.floor(cy-side/2)))
        c=min(w,int(np.ceil(cx+side/2)));d=min(h,int(np.ceil(cy+side/2)))
        # Require the full clipped target region inside the queried crop.
        if c-a<16 or d-b<16 or a>x or b>y or c<x+bw-1e-6 or d<y+bh-1e-6:
            stats['invalid']+=1;continue
        queries.append(dict(**r,region=(a,b,c,d)))
    stats['queries']=len(queries)
    return queries,stats

def plan(left,middle,right,raw_left,raw_mid,raw_right):
    assert left.shape==middle.shape==right.shape
    a=raw_left[raw_left[:,4]>=BASE];b=raw_right[raw_right[:,4]>=BASE]
    h,w=middle.shape[:2]
    if not len(a) or not len(b):
        return [],dict(pairs=0,gaps=0,invalid=0,duplicate=0,budget_skipped=0,queries=0)
    pl,ql=projected(left,middle,a[:,:4]);pr,qr=projected(right,middle,b[:,:4])
    return associate(a,b,pl,pr,ql,qr,raw_mid,w,h)

def local_candidate(query,p):
    x,y,x2,y2=query['region'];p=clip_boxes(p,x2-x,y2-y)
    p[:,:2]+=[x,y]
    sim=iou(query['seed'],p[:,:4])[0]
    idx=np.flatnonzero(sim>=CROP_IOU)
    if not len(idx):return None
    j=idx[np.argmax(p[idx,4]*np.sqrt(sim[idx]))]
    # Local score is common to all methods; agreement is a hard geometry gate.
    return p[j].copy(),float(sim[j])

def evidence(query,box,agreement):
    # These are degrees of evidence, not independent event probabilities.
    # Missing full-frame detection is NOT an operand with value zero.
    a=np.array([query['left'],query['right'],query['geometry'],box[4]],float)
    assert np.isfinite(a).all() and ((0<=a)&(a<=1)).all()
    return dict(crop_only=float(a[-1]),mean=float(a.mean()),
                minimum=float(a.min()),product=float(a.prod()))

def recheck(middle,queries,infer):
    result=[];stats=dict(queries=len(queries),rechecked=0,returned=0)
    for q in queries:
        x,y,x2,y2=q['region']
        p=infer(middle[y:y2,x:x2],CROP_INPUT)
        stats['rechecked']+=1
        r=local_candidate(q,p)
        if r is None:continue
        b,v=r;stats['returned']+=1
        result.append(dict(box=b,scores=evidence(q,b,v),seed=q['seed']))
    return result,stats

def accept(raw,local,base,method,threshold):
    assert base in BASES and method in METHODS
    original=raw[raw[:,4]>=base]
    out=[r.copy() for r in original]
    # No interpolation, no deletion of boxes above the chosen base threshold.
    for r in sorted(local,key=lambda a:-a['scores'][method]):
        if r['scores'][method]<threshold:continue
        if len(out)==CAP:break
        b=r['box']
        if iou(b[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<NMS:
            out.append(np.r_[b[:4],r['scores'][method]])
    return np.asarray(out,dtype=float).reshape(-1,5)
