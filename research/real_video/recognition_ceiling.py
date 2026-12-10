import math
import numpy as np
from visual import iou
from object_gap_recheck import local_candidate

VIEWS={"standard640":(2.5,96,1024,640),"tight640":(1.5,64,1024,640),"standard1024":(2.5,96,1024,1024)}
FLOOR=.01
OPERATING=.4

def crop_region(box,w,h,factor,minimum,maximum):
    x,y,bw,bh=map(float,box)
    if not np.isfinite(box).all() or min(bw,bh)<=0 or x<0 or y<0 or x+bw>w or y+bh>h:return None
    side=float(np.clip(factor*max(bw,bh),minimum,maximum));cx=x+bw/2;cy=y+bh/2
    x0=max(0,math.floor(cx-side/2));y0=max(0,math.floor(cy-side/2))
    x1=min(w,math.ceil(cx+side/2));y1=min(h,math.ceil(cy+side/2))
    if x1-x0<16 or y1-y0<16 or x0>x or y0>y or x1<x+bw or y1<y+bh:return None
    return x0,y0,x1,y1

def guided_frame(im,raw,gt,hit,infer):
    h,w=im.shape[:2];gt=np.asarray(gt,float).reshape(-1,4);hit=np.asarray(hit,bool)
    assert len(gt)==len(hit)
    misses=gt[~hit];raw=np.asarray(raw,float).reshape(-1,5)
    d={"misses":len(misses),"raw_floor_overlap":0,"physical_crop_calls":0};cache={};out={}
    for name,(factor,mn,mx,size) in VIEWS.items():
        proposals=[];valid=0;anyfloor=anyop=chosenfloor=chosenop=0
        for target in misses:
            region=crop_region(target,w,h,factor,mn,mx)
            if region is None:continue
            valid+=1;x,y,X,Y=region;key=(region,size)
            if key not in cache:cache[key]=np.asarray(infer(im[y:Y,x:X],size),float).reshape(-1,5)
            p=cache[key].copy();p[:,:2]+=[x,y]
            sim=iou(target[None],p[:,:4])[0]
            z=(sim>=.5)&(p[:,4]>=FLOOR);zo=(sim>=.5)&(p[:,4]>=OPERATING)
            anyfloor+=int(z.any());anyop+=int(zo.any());proposals.extend(p[z])
            local=cache[key].copy()
            q=local_candidate(dict(seed=target,region=region),local)
            if q is not None:
                b,_=q;bb=b.copy();bb[:2]+=[x,y]
                chosenfloor+=int(iou(target[None],bb[None,:4])[0,0]>=.5 and bb[4]>=FLOOR)
                chosenop+=int(iou(target[None],bb[None,:4])[0,0]>=.5 and bb[4]>=OPERATING)
        out[name]=np.asarray(proposals,float).reshape(-1,5)
        d.update({name+"_valid":valid,name+"_any_floor":anyfloor,name+"_any_operating":anyop,
                  name+"_chosen_floor":chosenfloor,name+"_chosen_operating":chosenop})
    d["physical_crop_calls"]=len(cache)
    return d,out
