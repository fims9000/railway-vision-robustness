"""Appearance-aware tracklet gap recovery with shared multiscale crop budget.

ByteTrack supplies persistent IDs; endpoint appearance and motion bridge gaps.
Interpolated boxes only center target-frame crops. All emitted boxes must come
from the frozen target-frame detector. Every scoring rule sees the same crops
and candidate detections. This is offline and non-causal.
"""
import math
import numpy as np
from visual import iou,clip_boxes
from object_gap_recheck import BASES,NMS,CAP,CROP_INPUT
from tracklet_appearance_tnorm import track_full_scored,gap_proposals,appearance_histogram,appearance_similarity

METHODS=("crop_only","appearance","geometry","support","mean","minimum","product",
         "lukasiewicz","appearance_crop","temporal_min","temporal_product")
CANDIDATES=("minimum","product","lukasiewicz")
CONTROLS=("crop_only","appearance","geometry","support","mean","appearance_crop","temporal_min","temporal_product")
BASES=(.40,.50)
GRID=(.001,.005,.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)
MAX_QUERIES=2
MAX_CROPS=4
VIEWS={"standard640":(2.5,96,1024),"tight640":(1.5,64,1024)}

def region_for_scale(seed,w,h,factor,minimum=64,maximum=1024):
    x,y,bw,bh=map(float,seed)
    if not np.isfinite(seed).all() or min(bw,bh)<=0:return None
    cx=x+bw/2;cy=y+bh/2
    side=float(np.clip(factor*max(bw,bh),minimum,maximum))
    x0=max(0,int(np.floor(cx-side/2)));y0=max(0,int(np.floor(cy-side/2)))
    x1=min(w,int(np.ceil(cx+side/2)));y1=min(h,int(np.ceil(cy+side/2)))
    if x1-x0<16 or y1-y0<16 or x0>x or y0>y or x1<x+bw-1e-6 or y1<y+bh-1e-6:return None
    return x0,y0,x1,y1

def schedule_shared(rows):
    """One common query schedule, independent of the output T-norm."""
    ranked=[]
    for r in rows:
        rank=float(np.mean([r["left"]["score"],r["right"]["score"],r["appearance_pair"],r["gap"]]))
        ranked.append((rank,r))
    chosen=[]
    for rank,r in sorted(ranked,key=lambda z:(-z[0],z[1]["track"])):
        if len(chosen)>=MAX_QUERIES:break
        if not any(iou(r["seed"],q["seed"])[0,0]>=NMS for q in chosen):
            q=dict(r);q["query_rank"]=rank;chosen.append(q)
    return chosen

def evidence_scores(q,box,seed_iou,app_local):
    e1=float(q["e"][0]);e2=float(q["e"][1]);app=float(q["appearance_pair"])
    gap=float(q["gap"]);conf=float(box[4]);geom=float(seed_iou);local_app=float(app_local)
    v=(e1,e2,app,gap,local_app,conf,geom)
    assert np.isfinite(v).all() and all(0<=x<=1 for x in v)
    return dict(crop_only=conf,appearance=local_app,geometry=geom,
        support=float(np.mean((e1,e2,app,gap))),
        mean=float(np.mean(v)),minimum=min(v),product=float(np.prod(v)),
        lukasiewicz=max(0.,float(sum(v)-6.)),
        appearance_crop=math.sqrt(local_app*conf),
        temporal_min=min(e1,e2,app,gap),temporal_product=e1*e2*app*gap)

def recheck_shared(image,rows,infer):
    """Two tracklet proposals x two crop scales: <= four real crop calls."""
    h,w=image.shape[:2];queries=schedule_shared(rows);cache={};local=[];diag={
        "proposals":len(rows),"queries":len(queries),"physical_crop_calls":0,
        "standard640_queries":0,"tight640_queries":0,"local_candidates":0,
        "tracks_queried":len({q["track"] for q in queries})}
    for q in queries:
        for view,(factor,minimum,maximum) in VIEWS.items():
            region=region_for_scale(q["seed"],w,h,factor,minimum,maximum)
            if region is None:continue
            x,y,X,Y=region;key=(region,CROP_INPUT)
            if key not in cache:
                cache[key]=np.asarray(infer(image[y:Y,x:X],CROP_INPUT),float).reshape(-1,5)
            p=clip_boxes(cache[key],X-x,Y-y)
            if not len(p):continue
            p[:,:2]+=[x,y];sim=iou(q["seed"],p[:,:4])[0]
            idx=np.flatnonzero(sim>=.30)
            diag[view+"_queries"]+=1
            for j in idx:
                box=p[j].copy()
                hist=appearance_histogram(image,box[:4])
                app_local=min(appearance_similarity(hist,q["left"]["hist"]),
                              appearance_similarity(hist,q["right"]["hist"]))
                scores=evidence_scores(q,box,float(sim[j]),float(app_local))
                local.append(dict(box=box,seed=q["seed"],track=q["track"],view=view,
                    query_rank=q["query_rank"],seed_iou=float(sim[j]),scores=scores))
                diag["local_candidates"]+=1
    diag["physical_crop_calls"]=len(cache)
    assert diag["physical_crop_calls"]<=MAX_CROPS
    return local,diag

def output(raw,local,base,method,threshold):
    assert base in BASES and method in METHODS
    original=np.asarray(raw,float).reshape(-1,5)
    original=original[original[:,4]>=base]
    out=list(original.copy())
    for r in sorted(local,key=lambda x:(-x["scores"][method],-x["query_rank"],x["track"])):
        score=float(r["scores"][method])
        if score<threshold or len(out)>=CAP:continue
        box=r["box"]
        if iou(box[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<NMS:
            out.append(np.r_[box[:4],score])
    result=np.asarray(out,float).reshape(-1,5)
    assert np.array_equal(result[:len(original)],original)
    return result
