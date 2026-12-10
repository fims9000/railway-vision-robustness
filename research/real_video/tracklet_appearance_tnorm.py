"""Tracklet-level appearance-aware fuzzy gap recovery.

A query is proposed only when ByteTrack associates the same object before and
after a missing frame. Interpolated geometry is used only to crop the target
image; the output must be a detector-produced local box. Appearance agreement
is an additional fuzzy membership, not a synthetic detection.
"""
from collections import defaultdict
import math
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from visual import iou
from object_gap_recheck import local_candidate, BASES, NMS, CAP, CROP_INPUT

MAX_GAP=6
MAX_CROPS=4
PRESENT=.50
HIST_H=16
HIST_S=8

def appearance_histogram(image,xywh):
    x,y,w,h=map(float,xywh);H,W=image.shape[:2]
    x0=max(0,int(np.floor(x)));y0=max(0,int(np.floor(y)))
    x1=min(W,int(np.ceil(x+w)));y1=min(H,int(np.ceil(y+h)))
    if x1-x0<2 or y1-y0<2:return np.zeros(HIST_H*HIST_S,dtype=float)
    # Central 80% suppresses platform/background pixels around loose boxes.
    dx=max(0,int(.1*(x1-x0)));dy=max(0,int(.1*(y1-y0)))
    roi=image[y0+dy:y1-dy or y1,x0+dx:x1-dx or x1]
    if not roi.size:return np.zeros(HIST_H*HIST_S,dtype=float)
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1],None,[HIST_H,HIST_S],[0,180,0,256]).reshape(-1).astype(float)
    total=hist.sum()
    return hist/total if total>0 else np.zeros_like(hist)

def appearance_similarity(a,b):
    a=np.asarray(a,float).reshape(-1);b=np.asarray(b,float).reshape(-1)
    if len(a)!=len(b) or not len(a) or a.sum()<=0 or b.sum()<=0:return 0.
    # Bhattacharyya coefficient (Hellinger affinity), bounded to [0,1].
    return float(np.clip(np.sqrt(a/a.sum()* (b/b.sum())).sum(),0,1))

def region_for(seed,w,h):
    x,y,bw,bh=map(float,seed);cx=x+bw/2;cy=y+bh/2
    side=float(np.clip(2.5*max(bw,bh),96,1024))
    x0=max(0,int(np.floor(cx-side/2)));y0=max(0,int(np.floor(cy-side/2)))
    x1=min(w,int(np.ceil(cx+side/2)));y1=min(h,int(np.ceil(cy+side/2)))
    if x1-x0<16 or y1-y0<16 or x0>x or y0>y or x1<x+bw-1e-6 or y1<y+bh-1e-6:return None
    return x0,y0,x1,y1

def dedupe_track_observations(rows):
    """Keep the strongest detector match when a tracker emits duplicate IDs."""
    best={}
    for r in rows:
        key=(int(r['frame']),int(r['track']))
        rank=(float(r.get('association_iou',0.)),float(r.get('score',0.)))
        old=best.get(key)
        if old is None or rank>(float(old.get('association_iou',0.)),float(old.get('score',0.))):
            best[key]=r
    return [best[k] for k in sorted(best)]

def track_full_scored(images,raw):
    """Run the same frozen ByteTrack association and retain matched detector scores."""
    assert len(images)==len(raw)
    import supervision as sv
    from trackers import ByteTrackTracker
    tracker=ByteTrackTracker();rows=[]
    for t,p in enumerate(raw):
        b=p[:,:4].copy();b[:,2:]+=b[:,:2]
        det=sv.Detections(xyxy=b,confidence=p[:,4],class_id=np.zeros(len(b),dtype=int)) if len(b) else sv.Detections.empty()
        out=tracker.update(det)
        if out.tracker_id is None or not len(out.tracker_id):continue
        tb=np.asarray(out.xyxy,float);tb_xywh=np.c_[tb[:,:2],tb[:,2:]-tb[:,:2]];sim=iou(tb_xywh,p[:,:4])
        ri,ci=linear_sum_assignment(-sim) if sim.size else ([],[])
        for r,c in zip(ri,ci):
            if sim[r,c]<.30:continue
            q=p[c];hist=appearance_histogram(images[t],q[:4])
            rows.append(dict(frame=t,track=int(out.tracker_id[r]),box=q[:4].copy(),
                score=float(q[4]),hist=hist,association_iou=float(sim[r,c])))
    return dedupe_track_observations(rows)

def gap_proposals(images,raw,tracks):
    """Build missing-frame queries from a single persistent track identity."""
    grouped=defaultdict(list)
    for r in tracks:grouped[r['track']].append(r)
    proposals=[[] for _ in images]
    for ident,obs in grouped.items():
        obs.sort(key=lambda r:r['frame'])
        for a,b in zip(obs,obs[1:]):
            dt=b['frame']-a['frame']
            if not 2<=dt<=MAX_GAP:continue
            app=appearance_similarity(a['hist'],b['hist'])
            gap=math.exp(-.15*(dt-2))
            for t in range(a['frame']+1,b['frame']):
                u=(t-a['frame'])/dt
                seed=(1-u)*a['box']+u*b['box']
                h,w=images[t].shape[:2]
                if len(raw[t]) and iou(seed,raw[t][raw[t][:,4]>=.4,:4]).max(initial=0)>=PRESENT:continue
                region=region_for(seed,w,h)
                if region is None:continue
                e=(float(a['score']),float(b['score']))
                components=(e[0],e[1],app,gap)
                proposals[t].append(dict(track=int(ident),seed=seed,region=region,
                    left=a,right=b,e=e,appearance_pair=app,gap=gap,
                    min_score=min(components),product=float(np.prod(components)),
                    mean=float(np.mean(components))))
    # Non-maximum suppression is per target frame; the crop budget is applied later.
    for t,rows in enumerate(proposals):
        keep=[]
        for r in sorted(rows,key=lambda q:(-q['product'],-q['mean'],q['track'])):
            if len(keep)>=MAX_CROPS*4:break
            if not any(iou(r['seed'],v['seed'])[0,0]>=NMS for v in keep):keep.append(r)
        proposals[t]=keep
    return proposals

def schedule(rows,rule):
    chosen=[]
    for r in sorted(rows,key=lambda q:(-q[rule],-q['appearance_pair'],q['track'])):
        if len(chosen)>=MAX_CROPS:break
        if not any(iou(r['seed'],v['seed'])[0,0]>=NMS for v in chosen):chosen.append(r)
    return chosen

def recheck_tracklets(image,rows,infer):
    schedules={r:schedule(rows,r) for r in ('product','mean')}
    cache={};local={}
    for rule,queries in schedules.items():
        found=[]
        for q in queries:
            x,y,x2,y2=q['region']
            if q['region'] not in cache:cache[q['region']]=infer(image[y:y2,x:x2],CROP_INPUT)
            result=local_candidate(q,cache[q['region']])
            if result is None:continue
            box,agreement=result;hist=appearance_histogram(image,box[:4])
            app_local=min(appearance_similarity(hist,q['left']['hist']),
                          appearance_similarity(hist,q['right']['hist']))
            e1,e2=q['e'];l=float(box[4]);app=q['appearance_pair'];gap=q['gap']
            vals=(e1,e2,app,gap,app_local,l)
            found.append(dict(box=box,seed=q['seed'],track=q['track'],scores=dict(
                crop_only=l,
                mean=float(np.mean(vals)),
                minimum=min(vals),
                product=float(np.prod(vals)),
                appearance=app_local,
                temporal_min=min(e1,e2,gap),
                temporal_product=e1*e2*gap)))
        local[rule]=found
    return schedules,local,dict(product_queries=len(schedules['product']),
        mean_queries=len(schedules['mean']),product_returned=len(local['product']),
        mean_returned=len(local['mean']),physical_crop_calls=len(cache))

def output(raw,local,base,method,threshold):
    assert base in BASES and method in ('crop_only','mean','minimum','product','appearance','appearance_pair','temporal_min','temporal_product')
    out=list(raw[raw[:,4]>=base].copy())
    schedule_name='mean' if method=='mean' else 'product'
    for r in sorted(local[schedule_name],key=lambda q:-q['scores'][method]):
        score=r['scores'][method]
        if score<threshold or len(out)>=CAP:continue
        if iou(r['box'][:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<NMS:
            out.append(np.r_[r['box'][:4],score])
    return np.asarray(out,dtype=float).reshape(-1,5)
