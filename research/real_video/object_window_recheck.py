"""Object-level fuzzy temporal agreement over a seven-frame window.

Only real local detections may be emitted. No GT in inference. The strongest
two distinct-frame observations are conjoined: absent observations are not
zero-valued operands. All choices fixed before this development experiment.
"""
import numpy as np
from visual import iou
from motion import optical_pair,project
from object_gap_recheck import gray,local_candidate,BASES,NMS,CAP,CROP_INPUT

RADIUS=3
SOURCE_FLOOR=.025
QUALITY=.25
OVERLAP=.30
PRESENT=.50
MAX_CROPS=4
GRID=(.00001,.0001,.001,.005,.01,.025,.05,.075,.1,.15,.2,.3,.4,.5,.65,.8,.95,1.01)
METHODS=('crop_only','mean_shared','minimum','product','mean_full')

def projected_rows(p,flow,reverse,scale,w,h):
    z,q=project(p[:,:4],flow,reverse,scale)
    a=np.clip(z[:,:2],[0,0],[w,h])
    b=np.clip(z[:,:2]+z[:,2:4],[0,0],[w,h])
    keep=(q>=QUALITY)&((b-a)>0).all(1)&np.isfinite(z).all(1)
    return np.c_[a,b-a,p[:,4],q][keep]

def projections(images,raw):
    """Direct bidirectional motion between real frames up to radius.
    Keep projected boxes and reliability, never cache full flow fields.
    Caller guarantees contiguous indices, common dimensions, same clip.
    """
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
            else:
                result[i][j]=result[j][i]=np.empty((0,6))
    return result

def region_for(z,w,h):
    x,y,bw,bh=z;cx=x+bw/2;cy=y+bh/2
    side=float(np.clip(2.5*max(bw,bh),96,1024))
    a=max(0,int(np.floor(cx-side/2)));b=max(0,int(np.floor(cy-side/2)))
    c=min(w,int(np.ceil(cx+side/2)));d=min(h,int(np.ceil(cy+side/2)))
    if c-a<16 or d-b<16 or a>x or b>y or c<x+bw-1e-6 or d<y+bh-1e-6:return None
    return a,b,c,d

def pool(current,near,t,w,h):
    """Each seed gets at most one observation from each other frame.
    Motion and overlap are common geometric evidence, not identity proof.
    Current weak boxes may locate a search seed, but do not count as an
    independent temporal observation.
    """
    keys=sorted(near)
    assert all(0<abs(s-t)<=RADIUS for s in keys)
    strong=current[current[:,4]>=.4]
    weak=current[current[:,4]<.4,:4]
    seeds=np.vstack([weak,*[near[s][:,:4] for s in keys]])
    # Only a missing/weak region, not a confident current detection.
    seeds=seeds[iou(seeds,strong[:,:4]).max(1,initial=0)<PRESENT]
    e=np.zeros((len(seeds),len(keys)),float)
    for j,s in enumerate(keys):
        p=near[s];v=iou(seeds,p[:,:4])
        # Each neighbor contributes one best geometrically compatible box.
        score=p[:,4]*np.sqrt(p[:,5])*np.exp(-.10*(abs(s-t)-1))
        e[:,j]=np.where(v>=OVERLAP,np.sqrt(v)*score[None,:],0.).max(1,initial=0)
    count=(e>0).sum(1)
    order=np.argsort(e,axis=1,kind='stable')
    result=[]
    for i in np.flatnonzero(count>=2):
        j,k=order[i,-2:]
        a,b=float(e[i,j]),float(e[i,k])
        r=region_for(seeds[i],w,h)
        if r is None:continue
        result.append(dict(id=int(i),seed=seeds[i].copy(),region=r,e=(a,b),
            support=int(count[i]),frames=(keys[j],keys[k]),
            both_sides=bool((keys[j]-t)*(keys[k]-t)<0),
            product=a*b,mean=(a+b)/2))
    return result,dict(seed_count=len(seeds),supported=int((count>=2).sum()),valid_pool=len(result))

def schedule(rows,rule):
    chosen=[]
    for r in sorted(rows,key=lambda a:(-a[rule],-a['support'],a['id'])):
        if len(chosen)==MAX_CROPS:break
        if not any(iou(r['seed'],q['seed'])[0,0]>=NMS for q in chosen):
            chosen.append(r)
    return chosen

def recheck(middle,rows,infer):
    """Equal four-query budget per policy; cache union for ablation."""
    schedules={r:schedule(rows,r) for r in ('product','mean')}
    cache={};outputs={}
    for rule,queries in schedules.items():
        local=[]
        for q in queries:
            region=q['region'];x,y,x2,y2=region
            if region not in cache:cache[region]=infer(middle[y:y2,x:x2],CROP_INPUT)
            res=local_candidate(q,cache[region])
            if res is None:continue
            b,agreement=res;a,c=q['e'];l=float(b[4])
            v=dict(crop_only=l,mean_shared=(a+c+l)/3,minimum=min(a,c,l),product=a*c*l,mean_full=(a+c+l)/3)
            assert all(0<=x<=1 for x in v.values())
            local.append(dict(box=b,scores=v,seed=q['seed'],support=q['support']))
        outputs[rule]=local
    stats=dict(physical_crop_calls=len(cache),product_queries=len(schedules['product']),
        mean_queries=len(schedules['mean']),product_returned=len(outputs['product']),mean_returned=len(outputs['mean']),
        same_query_ids=len({v['id'] for v in schedules['product']}&{v['id'] for v in schedules['mean']}),
        product_both_sides=sum(int(v['both_sides']) for v in schedules['product']))
    return schedules,outputs,stats

def output(raw,local,base,method,threshold):
    from object_gap_recheck import accept
    # Existing accept() has a v1 mode assertion; use identical merge logic,
    # including immutable accepted original boxes and max 300.
    assert base in BASES and method in METHODS
    out=list(raw[raw[:,4]>=base].copy())
    for r in sorted(local,key=lambda a:-a['scores'][method]):
        s=r['scores'][method]
        if s<threshold:continue
        if len(out)==CAP:break
        b=r['box']
        if iou(b[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<NMS:
            out.append(np.r_[b[:4],s])
    return np.asarray(out,dtype=float).reshape(-1,5)
