"""Scene/scale-adaptive object-level T-norms for temporal visual recheck.

The method keeps the object-level hypothesis: detections of the same candidate
in distinct neighboring frames support a search in the actual target image.
Absolute confidence/IoU/flow cutoffs are replaced by local empirical
membership normalization; a fixed source floor, two-frame requirement and
four-crop compute budget remain. No GT or synthetic box is used at inference.
"""
from collections import defaultdict
import math
import numpy as np
from visual import iou
from motion import optical_pair, project
from object_window_recheck import gray
from object_gap_recheck import local_candidate, BASES, NMS, CAP, CROP_INPUT

RADIUS=3
SOURCE_FLOOR=.025
PRESENT=.50
MAX_CROPS=4
SHRINKAGE=8.0
SIZE=1792
GRID=(.00001,.0001,.001,.005,.01,.025,.05,.075,.1,.15,.2,.3,.4,.5,.65,.8,.95,1.01)
METHODS=('crop_only','mean_shared','minimum','product','mean_full','mean_crop_only',
         'adaptive_min','adaptive_product','adaptive_min_mean','adaptive_product_mean')

def size_bin(height):
    return 0 if height<32 else 1 if height<64 else 2

def empirical_cdf(value, values):
    """Finite-sample mid-rank CDF in (0,1), deterministic for ties."""
    v=np.asarray(values,dtype=float).reshape(-1)
    if not len(v):return .5
    assert np.isfinite(v).all() and np.isfinite(value)
    lt=int(np.count_nonzero(v<value));eq=int(np.count_nonzero(v==value))
    return float((lt+.5*eq+1.)/(len(v)+1.))

def adaptive_membership(value, same_scale, all_values, shrinkage=SHRINKAGE):
    """Scale-conditioned rank, shrunk toward the local scene-wide rank."""
    same=np.asarray(same_scale,dtype=float).reshape(-1)
    allv=np.asarray(all_values,dtype=float).reshape(-1)
    if not len(allv):return float(np.clip(value,0,1))
    global_rank=empirical_cdf(value,allv)
    if not len(same):return global_rank
    scale_rank=empirical_cdf(value,same);n=float(len(same))
    return float((n*scale_rank+shrinkage*global_rank)/(n+shrinkage))

def projected_rows(p,flow,reverse,scale,w,h):
    z,q=project(p[:,:4],flow,reverse,scale)
    a=np.clip(z[:,:2],[0,0],[w,h]);b=np.clip(z[:,:2]+z[:,2:4],[0,0],[w,h])
    keep=(q>0)&((b-a)>0).all(1)&np.isfinite(z).all(1)
    return np.c_[a,b-a,p[:,4],q][keep]

def projections(images,raw):
    """Direct bidirectional motion between real frames up to radius 3."""
    assert len(images)==len(raw) and len({im.shape for im in images})==1
    n=len(images);result=[{} for _ in images]
    gs=[gray(im) for im in images];h,w=images[0].shape[:2]
    source=[p[p[:,4]>=SOURCE_FLOOR] for p in raw]
    for i in range(n):
        for j in range(i+1,min(n,i+RADIUS+1)):
            a,s=gs[i];b,t=gs[j];assert a.shape==b.shape and s==t
            if len(source[i]) or len(source[j]):
                f,r=optical_pair(a,b)
                result[j][i]=projected_rows(source[i],f,r,s,w,h)
                result[i][j]=projected_rows(source[j],r,f,s,w,h)
            else:result[i][j]=result[j][i]=np.empty((0,6))
    return result

def region_for(seed,w,h):
    x,y,bw,bh=map(float,seed);cx=x+bw/2;cy=y+bh/2
    side=float(np.clip(2.5*max(bw,bh),96,1024))
    x0=max(0,int(np.floor(cx-side/2)));y0=max(0,int(np.floor(cy-side/2)))
    x1=min(w,int(np.ceil(cx+side/2)));y1=min(h,int(np.ceil(cy+side/2)))
    if x1-x0<16 or y1-y0<16 or x0>x or y0>y or x1<x+bw-1e-6 or y1<y+bh-1e-6:return None
    return x0,y0,x1,y1

def pool(current,near,t,w,h):
    """Build per-object temporal memberships from distinct neighboring frames."""
    keys=sorted(near);assert all(0<abs(s-t)<=RADIUS for s in keys)
    strong=current[current[:,4]>=.4];weak=current[current[:,4]<.4,:4]
    seeds=np.vstack([weak,*[near[s][:,:4] for s in keys]]) if keys else weak.copy()
    if not len(seeds):return [],dict(seed_count=0,supported=0,valid_pool=0,positive_projections=0)
    if len(strong):seeds=seeds[iou(seeds,strong[:,:4]).max(1,initial=0)<PRESENT]
    rows=[];all_e=[];bin_e=defaultdict(list);positive=0
    for seed in seeds:
        evidence=[];h1792=float(seed[3])*SIZE/max(w,h);b=size_bin(h1792)
        for s in keys:
            p=near[s]
            if not len(p):continue
            sim=iou(seed,p[:,:4])[0];valid=(sim>0)&(p[:,5]>0)
            if not valid.any():continue
            score=p[:,4]*np.sqrt(np.maximum(p[:,5],0))*np.sqrt(np.maximum(sim,0))*math.exp(-.10*(abs(s-t)-1))
            score=np.where(valid,score,0.);j=int(np.argmax(score));v=float(score[j])
            if v<=0:continue
            evidence.append(dict(value=v,frame=int(s)));positive+=1
        if len(evidence)<2:continue
        evidence.sort(key=lambda x:(-x['value'],x['frame']));best=evidence[:2]
        region=region_for(seed,w,h)
        if region is None:continue
        rows.append(dict(id=len(rows),seed=np.asarray(seed,float),region=region,evidence=evidence,
            e=(best[0]['value'],best[1]['value']),frames=(best[0]['frame'],best[1]['frame']),
            support=len(evidence),both_sides=bool((best[0]['frame']-t)*(best[1]['frame']-t)<0),size_bin=b))
        all_e.extend(v['value'] for v in evidence);bin_e[b].extend(v['value'] for v in evidence)
    for r in rows:
        a,b=r['e'];r['mu']=(adaptive_membership(a,bin_e[r['size_bin']],all_e),
                            adaptive_membership(b,bin_e[r['size_bin']],all_e))
        r['product']=r['mu'][0]*r['mu'][1];r['mean']=(r['mu'][0]+r['mu'][1])/2
    return rows,dict(seed_count=len(seeds),supported=sum(r['support']>=2 for r in rows),
        valid_pool=len(rows),positive_projections=positive)

def schedule(rows,rule):
    chosen=[]
    for r in sorted(rows,key=lambda a:(-a[rule],-a['support'],a['id'])):
        if len(chosen)>=MAX_CROPS:break
        if not any(iou(r['seed'],q['seed'])[0,0]>=NMS for q in chosen):chosen.append(r)
    return chosen

def recheck(middle,rows,infer):
    schedules={r:schedule(rows,r) for r in ('product','mean')};cache={};outputs={}
    for rule,queries in schedules.items():
        local=[]
        for q in queries:
            x,y,x2,y2=q['region']
            if q['region'] not in cache:cache[q['region']]=infer(middle[y:y2,x:x2],CROP_INPUT)
            res=local_candidate(q,cache[q['region']])
            if res is None:continue
            b,agreement=res;a,c=q['e'];l=float(b[4])
            v=dict(crop_only=l,mean_shared=(a+c+l)/3,minimum=min(a,c,l),
                product=a*c*l,mean_full=(a+c+l)/3)
            local.append(dict(box=b,scores=v,seed=q['seed'],support=q['support']))
        outputs[rule]=local
    return schedules,outputs,dict(physical_crop_calls=len(cache),product_queries=len(schedules['product']),
        mean_queries=len(schedules['mean']),product_returned=len(outputs['product']),mean_returned=len(outputs['mean']),
        same_query_ids=len({v['id'] for v in schedules['product']}&{v['id'] for v in schedules['mean']}),
        product_both_sides=sum(int(v['both_sides']) for v in schedules['product']))

def add_adaptive_local_scores(frames):
    """Calibrate local crop scores within a +/-3-frame, scale-matched window."""
    for t,frame in enumerate(frames):
        lo=max(0,t-RADIUS);hi=min(len(frames),t+RADIUS+1)
        for rule in ('product','mean'):
            pool_all=[];pool_bins=defaultdict(list)
            for k in range(lo,hi):
                f=frames[k];qmap={tuple(q['seed']):q for q in f['schedules'][rule]}
                for r in f['local'][rule]:
                    q=qmap[tuple(r['seed'])];x0,y0,x1,y1=q['region'];side=max(x1-x0,y1-y0)
                    h640=float(q['seed'][3])*CROP_INPUT/max(side,1);b=size_bin(h640);score=float(r['box'][4])
                    pool_all.append(score);pool_bins[b].append(score)
            qmap={tuple(q['seed']):q for q in frame['schedules'][rule]}
            for r in frame['local'][rule]:
                q=qmap[tuple(r['seed'])];x0,y0,x1,y1=q['region'];side=max(x1-x0,y1-y0)
                h640=float(q['seed'][3])*CROP_INPUT/max(side,1);b=size_bin(h640);l=float(r['box'][4])
                mu_l=adaptive_membership(l,pool_bins[b],pool_all);u1,u2=q['mu']
                r['scores']['adaptive_min']=min(u1,u2,mu_l)
                r['scores']['adaptive_product']=u1*u2*mu_l
                r['scores']['adaptive_mean']=(u1+u2+mu_l)/3
    return frames

def output(raw,local,base,method,threshold):
    assert base in BASES and method in METHODS
    schedule_name='mean' if method in ('mean_full','mean_crop_only','adaptive_min_mean','adaptive_product_mean') else 'product'
    score_name={'crop_only':'crop_only','mean_crop_only':'crop_only','mean_shared':'mean_shared',
        'minimum':'minimum','product':'product','mean_full':'mean_full',
        'adaptive_min':'adaptive_min','adaptive_product':'adaptive_product',
        'adaptive_min_mean':'adaptive_min','adaptive_product_mean':'adaptive_product'}[method]
    out=list(raw[raw[:,4]>=base].copy())
    for r in sorted(local[schedule_name],key=lambda a:-a['scores'][score_name]):
        s=r['scores'][score_name]
        if s<threshold or len(out)>=CAP:continue
        b=r['box']
        if iou(b[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<NMS:out.append(np.r_[b[:4],s])
    return np.asarray(out,dtype=float).reshape(-1,5)
