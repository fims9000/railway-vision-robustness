"""Image-verified recovery: full-image detector, tracked gaps, local re-detection.
Detector interface accepts a list of BGR images and image size, returns xywh+score.
No reference labels are used by this module.
"""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

BASE_CONF=.25
LOW_CONF=.01
MAX_CROPS=4
CROP_SIZE=320
MAX_GAP=6

def boxes(x):
    return np.asarray(x,dtype=float).reshape(-1,4)

def iou(a,b):
    a=boxes(a);b=boxes(b)
    lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,:2]+a[:,None,2:],b[None,:,:2]+b[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(axis=2)
    return inter/np.maximum(a[:,None,2:].prod(axis=2)+b[None,:,2:].prod(axis=2)-inter,1e-12)

def clip_boxes(p,w,h):
    p=np.asarray(p,dtype=float).reshape(-1,5).copy()
    p=p[np.isfinite(p).all(axis=1)&(p[:,2:4]>0).all(axis=1)&(p[:,4]>=LOW_CONF)&(p[:,4]<=1)]
    end=np.clip(p[:,:2]+p[:,2:4],[0,0],[w,h]);p[:,:2]=np.clip(p[:,:2],[0,0],[w,h]);p[:,2:4]=end-p[:,:2]
    return p[(p[:,2:4]>0).all(axis=1)]

def suppress(p,threshold=.5):
    out=[]
    for r in p[np.argsort(-p[:,4],kind='stable')]:
        if iou(r[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<threshold:out.append(r)
    return np.asarray(out).reshape(-1,5)

def gap_targets(tracks,n):
    targets=defaultdict(list)
    for ident in sorted(set(tracks[:,1])):
        x=tracks[tracks[:,1]==ident];x=x[np.argsort(x[:,0])]
        for a,b in zip(x,x[1:]):
            dt=int(b[0]-a[0])
            if not 2<=dt<=MAX_GAP:continue
            for t in range(int(a[0])+1,int(b[0])):
                if 0<=t<n:
                    u=(t-a[0])/dt;target=(1-u)*a[2:6]+u*b[2:6]
                    targets[t].append((target,dt,int(ident)))
    return targets

def crop_window(box,w,h):
    x,y,bw,bh=map(float,box)
    cx=x+bw/2;cy=y+bh/2
    size=float(np.clip(2.5*max(bw,bh),96,640))
    x0=max(0,int(np.floor(cx-size/2)));y0=max(0,int(np.floor(cy-size/2)))
    x1=min(w,int(np.ceil(cx+size/2)));y1=min(h,int(np.ceil(cy+size/2)))
    return x0,y0,x1,y1

def plan_crops(raw,base,gaps,w,h):
    # At most two from each source initially, then fill unused budget.
    # Gap targets have no detector score and never become output boxes by themselves.
    weak=[(r[:4],0,float(r[4])) for r in raw if r[4]<BASE_CONF and iou(r[:4],base).max(initial=0)<.5]
    weak.sort(key=lambda x:-x[2])
    gap=[(b,1,1./dt) for b,dt,_ in gaps if iou(b,base).max(initial=0)<.3]
    gap.sort(key=lambda x:-x[2])
    out=[]
    for b,kind,q in [*gap[:2],*weak[:2],*gap[2:],*weak[2:]]:
        if len(out)==MAX_CROPS:break
        if any(iou(b,v[0])[0,0]>=.5 for v in out):continue
        region=crop_window(b,w,h)
        if region[2]-region[0]<16 or region[3]-region[1]<16:continue
        out.append((b,kind,region))
    return out

def local_match(seed,p,region):
    # One visual detection per query, in source-image coordinates.
    p=np.asarray(p,float).reshape(-1,5).copy()
    x0,y0,x1,y1=region;p=clip_boxes(p,x1-x0,y1-y0);p[:,:2]+=[x0,y0]
    if not len(p):return None
    sim=iou(seed,p[:,:4])[0];eligible=np.flatnonzero(sim>=.15)
    if not len(eligible):return None
    j=eligible[np.argmax(p[eligible,4]*np.sqrt(sim[eligible]))]
    return p[j],float(sim[j])

def candidates(raw,base,local):
    # Same immutable candidate boxes for all verifiers. Keep the original raw
    # boxes unchanged; add genuinely new local visual boxes after deduplication.
    weak=raw[raw[:,4]<BASE_CONF]
    weak=suppress(weak) if len(weak) else np.empty((0,5))
    rows=[]
    for r in weak:
        if iou(r[:4],base).max(initial=0)<.5:rows.append([*r[:4],r[4],0.,0.,0.,0.])
    # columns: xywh, raw score, local score, local agreement, checked, new-local
    for seed,source,result in local:
        # Mark weak proposals near a queried region even if the second pass fails.
        for r in rows:
            if iou(seed,r[:4])[0,0]>=.3:r[7]=1.
        if result is None:continue
        p,agreement=result
        if iou(p[:4],base).max(initial=0)>=.5:continue
        sim=iou(p[:4],np.asarray(rows).reshape(-1,9)[:,:4])[0]
        if len(sim) and sim.max()>=.5:
            j=int(np.argmax(sim));r=rows[j]
            if p[4]*sim[j]>r[5]*r[6]:r[5]=p[4];r[6]=float(sim[j]);r[7]=1.
        else:rows.append([*p[:4],0.,p[4],agreement,1.,1.])
    return np.asarray(rows,float).reshape(-1,9)

def track_full(raw):
    # Use the same frozen default ByteTrack implementation as previous runs.
    import supervision as sv
    from trackers import ByteTrackTracker
    tr=ByteTrackTracker();rows=[]
    for t,p in enumerate(raw):
        b=p[:,:4].copy();b[:,2:]+=b[:,:2]
        d=sv.Detections(xyxy=b,confidence=p[:,4],class_id=np.zeros(len(b),dtype=int)) if len(b) else sv.Detections.empty()
        out=tr.update(d)
        if out.tracker_id is None:continue
        for ident,q in zip(out.tracker_id,out.xyxy):
            if ident>=0 and np.isfinite(q).all() and (q[2:]>q[:2]).all():rows.append([t,int(ident),q[0],q[1],q[2]-q[0],q[3]-q[1]])
    x=np.asarray(rows,float).reshape(-1,6)
    assert len(set(map(tuple,x[:,:2])))==len(x)
    return x

def extract(frames,detect,track_fn=track_full):
    # Pass one: identical low-threshold full-image detector for all methods.
    # Pass two: sparse local crops; geometry predicts a region, never a person.
    raw=detect(frames,640);assert len(raw)==len(frames)
    raw=[clip_boxes(p,im.shape[1],im.shape[0]) for p,im in zip(raw,frames)]
    base=[p[p[:,4]>=BASE_CONF,:4].copy() for p in raw]
    tr=track_fn(raw);gaps=gap_targets(tr,len(frames));jobs=[];patches=[]
    for t,im in enumerate(frames):
        h,w=im.shape[:2]
        for seed,source,region in plan_crops(raw[t],base[t],gaps[t],w,h):
            x0,y0,x1,y1=region;jobs.append((t,seed,source,region));patches.append(im[y0:y1,x0:x1])
    local=defaultdict(list)
    results=detect(patches,CROP_SIZE) if patches else []
    assert len(results)==len(jobs)
    for (t,seed,source,region),p in zip(jobs,results):local[t].append((seed,source,local_match(seed,p,region)))
    rows=[candidates(raw[t],base[t],local[t]) for t in range(len(frames))]
    return raw,base,tr,rows,dict(frames=len(frames),full_calls=len(frames),crop_calls=len(jobs),gap_crops=sum(x[2]==1 for x in jobs),weak_crops=sum(x[2]==0 for x in jobs),new_local_candidates=sum(int(x[:,8].sum()) for x in rows),candidates=sum(map(len,rows)))

def temporal_features(raw,tr,rows,base):
    # Independent and same-ID two-sided support in a local temporal window.
    byframe=defaultdict(list)
    for r in tr:byframe[int(r[0])].append(r)
    allx=[];mapping=[]
    for t,p in enumerate(rows):
        if not len(p):continue
        b=p[:,:4];left=defaultdict(lambda:np.zeros(len(b)));right=defaultdict(lambda:np.zeros(len(b)))
        nearby=[[],[]]
        for dt in [-4,-3,-2,-1,1,2,3,4]:
            z=t+dt
            if not 0<=z<len(raw):continue
            k=0 if dt<0 else 1;d=np.exp(-.15*(abs(dt)-1))
            for r in byframe[z]:
                v=iou(b,r[2:6])[:,0]*d;dst=left if k==0 else right
                dst[int(r[1])]=np.maximum(dst[int(r[1])],v)
            if len(raw[z]):nearby[k].append(np.max(iou(b,raw[z][:,:4])*raw[z][:,4][None,:],axis=1)*d)
        def mx(d):return np.max(np.stack(list(d.values())),axis=0) if d else np.zeros(len(b))
        L=mx(left);R=mx(right);I=np.minimum(L,R);C=mx({i:np.minimum(left[i],right[i]) for i in left.keys()&right.keys()})
        assert np.all(C<=I+1e-12)
        nl=[np.max(np.stack(v),axis=0) if v else np.zeros(len(b)) for v in nearby]
        spatial=np.c_[p[:,4],np.log(np.maximum(b[:,2]*b[:,3],1)),np.log(np.maximum(b[:,2]/b[:,3],1e-6)),iou(b,base[t]).max(axis=1,initial=0),np.full(len(b),np.log1p(len(b)))]
        visual=p[:,5:9]
        time=np.c_[L,R,I,C,I-C,nl[0],nl[1]]
        X=np.c_[spatial,visual,time]
        allx.append(X);mapping.extend((t,j) for j in range(len(b)))
    return np.vstack(allx) if allx else np.empty((0,16)),mapping
