"""Label-guided bottleneck diagnostic ONLY, never an inference method.

For every baseline FN, give the frozen crop detector the true target location
and test whether real pixels support a correct box. Separate candidate geometry,
crop-selection loss and confidence. No ground-truth-guided prediction is
reported as deployable accuracy; no threshold is fitted.
"""
import math
import numpy as np

VIEWS={"standard640":(2.5,96,1024,640),"tight640":(1.5,64,1024,640),"standard1024":(2.5,96,1024,1024)}
FLOOR=.01
OPERATING=.4
CROP_IOU=.30

def box_iou(target,boxes):
    a=np.asarray(target,dtype=float).reshape(4)
    b=np.asarray(boxes,dtype=float).reshape(-1,4)
    if not len(b):return np.empty(0,dtype=float)
    lo=np.maximum(a[:2],b[:,:2]);hi=np.minimum(a[:2]+a[2:],b[:,:2]+b[:,2:])
    inter=np.maximum(hi-lo,0).prod(1)
    union=a[2:].prod()+(b[:,2:]).prod(1)-inter
    return inter/np.maximum(union,1e-12)

def clip_crop_predictions(pred,width,height):
    p=np.asarray(pred,dtype=float).reshape(-1,5).copy()
    keep=np.isfinite(p).all(1)&(p[:,2:4]>0).all(1)&(p[:,4]>=0)&(p[:,4]<=1)
    p=p[keep]
    if not len(p):return p
    end=np.clip(p[:,:2]+p[:,2:4],[0,0],[width,height])
    p[:,:2]=np.clip(p[:,:2],[0,0],[width,height]);p[:,2:4]=end-p[:,:2]
    return p[(p[:,2:4]>0).all(1)]

def crop_region(box,w,h,factor,minimum,maximum):
    x,y,bw,bh=map(float,box)
    if not np.isfinite(box).all() or min(bw,bh)<=0 or x<0 or y<0 or x+bw>w or y+bh>h:return None
    side=float(np.clip(factor*max(bw,bh),minimum,maximum));cx=x+bw/2;cy=y+bh/2
    x0=max(0,math.floor(cx-side/2));y0=max(0,math.floor(cy-side/2))
    x1=min(w,math.ceil(cx+side/2));y1=min(h,math.ceil(cy+side/2))
    if x1-x0<16 or y1-y0<16 or x0>x or y0>y or x1<x+bw or y1<y+bh:return None
    return x0,y0,x1,y1

def best_local(target,region,p):
    x,y,X,Y=region
    p=clip_crop_predictions(p,X-x,Y-y)
    p=p[p[:,4]>=FLOOR]
    if not len(p):return None
    p[:,:2]+=[x,y];sim=box_iou(target,p[:,:4])
    ids=np.flatnonzero(sim>=CROP_IOU)
    if not len(ids):return None
    j=ids[np.argmax(p[ids,4]*np.sqrt(sim[ids]))]
    return p[j].copy(),float(sim[j])

def guided_frame(im,raw,gt,hit,infer):
    """Call infer on GT-guided crops; return aggregate diagnostics and real boxes."""
    h,w=im.shape[:2];gt=np.asarray(gt,float).reshape(-1,4);hit=np.asarray(hit,bool)
    assert len(gt)==len(hit)
    misses=gt[~hit];raw=np.asarray(raw,float).reshape(-1,5)
    d={"misses":len(misses),"raw_floor_overlap":0,"raw_operating_overlap":0,
       "raw_floor_only":0,"any_view_floor":0,"any_view_operating":0,
       "new_geometry_floor":0,"new_geometry_operating":0,"physical_crop_calls":0}
    cache={};out={name:[] for name in VIEWS}
    for name in VIEWS:
        for t in ("any_floor","any_operating","chosen_floor","chosen_operating","geometry_only"):
            d[name+"_"+t]=0
        for t in ("best_match_score_sum","best_match_iou_sum","best_any_iou_sum"):
            d[name+"_"+t]=0.0
        d[name+"_best_match_count"]=0
    for target in misses:
        raw_iou=box_iou(target,raw[:,:4])
        raw_floor=bool(((raw_iou>=.5)&(raw[:,4]>=FLOOR)).any())
        raw_operating=bool(((raw_iou>=.5)&(raw[:,4]>=OPERATING)).any())
        d["raw_floor_overlap"]+=int(raw_floor);d["raw_operating_overlap"]+=int(raw_operating)
        d["raw_floor_only"]+=int(raw_floor and not raw_operating)
        row_views={};any_floor=any_operating=False
        for name,(factor,mn,mx,size) in VIEWS.items():
            region=crop_region(target,w,h,factor,mn,mx)
            v=dict(valid=region is not None,any_floor=False,any_operating=False,
                   chosen_floor=False,chosen_operating=False,best_match_score=0.0,
                   best_match_iou=0.0,best_any_iou=0.0)
            if region is not None:
                x,y,X,Y=region;key=(region,size)
                if key not in cache:cache[key]=np.asarray(infer(im[y:Y,x:X],size),float).reshape(-1,5)
                p=clip_crop_predictions(cache[key],X-x,Y-y)
                if len(p):
                    mapped=p.copy();mapped[:,:2]+=[x,y]
                    sim=box_iou(target,mapped[:,:4])
                    v["best_any_iou"]=float(sim.max(initial=0))
                    matches=sim>=.5
                    if matches.any():
                        best=int(np.argmax(np.where(matches,mapped[:,4],-1)))
                        v["best_match_score"]=float(mapped[best,4]);v["best_match_iou"]=float(sim[best])
                    v["any_floor"]=bool((matches&(mapped[:,4]>=FLOOR)).any())
                    v["any_operating"]=bool((matches&(mapped[:,4]>=OPERATING)).any())
                    out[name].extend(mapped[(matches&(mapped[:,4]>=FLOOR))].tolist())
                selected=best_local(target,region,cache[key])
                if selected is not None:
                    b,_=selected
                    sim=float(box_iou(target,b[:4])[0])
                    v["chosen_floor"]=sim>=.5 and b[4]>=FLOOR
                    v["chosen_operating"]=sim>=.5 and b[4]>=OPERATING
                v["geometry_only"]=v["best_any_iou"]>=.5 and not v["any_floor"]
                d[name+"_best_any_iou_sum"]+=v["best_any_iou"]
                d[name+"_best_match_score_sum"]+=v["best_match_score"]
                d[name+"_best_match_iou_sum"]+=v["best_match_iou"]
                d[name+"_best_match_count"]+=int(v["best_match_score"]>0)
                for k in ("any_floor","any_operating","chosen_floor","chosen_operating","geometry_only"):
                    d[name+"_"+k]+=int(v[k])
            any_floor|=v["any_floor"];any_operating|=v["any_operating"]
            row_views[name]=v
        d["any_view_floor"]+=int(any_floor);d["any_view_operating"]+=int(any_operating)
        d["new_geometry_floor"]+=int(any_floor and not raw_floor)
        d["new_geometry_operating"]+=int(any_operating and not raw_operating)
    d["physical_crop_calls"]=len(cache)
    assert d["raw_floor_overlap"]<=d["misses"] and d["any_view_floor"]<=d["misses"]
    return d,{k:np.asarray(v,float).reshape(-1,5) for k,v in out.items()}
