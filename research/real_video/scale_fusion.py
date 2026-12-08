"""Development-only compute-matched global cross-scale evidence fusion.

One frozen YOLOv8s, two global views (896 and 1536) versus full1792.
No tile clipping, no retraining, no new independent-test claim.
"""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from visual import iou
from scale_diagnostic import global_nms,GRID
from railbench_diagnostics import merge

SIZES=(896,1536)
BASE_SIZE=1792
PIXELS=dict(full896=896**2,full1536=1536**2,full1792=1792**2,
            union=896**2+1536**2,uniform=896**2+1536**2,proposed=896**2+1536**2)
METHODS=tuple(PIXELS)
assert PIXELS['proposed']<=PIXELS['full1792']

def pair(low,high):
    s=iou(low[:,:4],high[:,:4]);ok=s>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+s))
    return [(int(a),int(b),float(s[a,b])) for a,b in zip(i,j) if ok[a,b]]

def nms(boxes):
    return global_nms([np.asarray(boxes,float).reshape(-1,5)],[(0,0,0,0)])

def fuse(low,high,scale,mode):
    """Scores are heuristic evidence, not calibrated posterior probabilities.
    Small-object low-scale evidence is discounted in geometry AND score.
    Uniform ablation removes size and scale weighting, keeping agreement.
    """
    assert mode in ('union','uniform','proposed') and scale>0
    low=np.asarray(low,float).reshape(-1,5);high=np.asarray(high,float).reshape(-1,5)
    assert np.isfinite(low).all() and np.isfinite(high).all()
    assert all(((a[:,4]>=.01)&(a[:,4]<=1)&(a[:,2:4]>0).all(1)).all() for a in (low,high))
    if mode=='union':return nms(np.vstack((high,low)))
    r=np.minimum(1.,low[:,3]*scale/32.) if mode=='proposed' else np.ones(len(low))
    hweight=(SIZES[1]/SIZES[0])**2 if mode=='proposed' else 1.
    pairs=pair(low,high);li={i for i,_,_ in pairs};hi={j for _,j,_ in pairs}
    out=[]
    for i,j,overlap in pairs:
        a,b=low[i],high[j]
        wa=a[4]*r[i]**2;wb=b[4]*hweight
        box=(wa*a[:4]+wb*b[:4])/(wa+wb)
        u=a[4]*r[i];v=b[4]
        score=max(u,v)+(1-max(u,v))*min(u,v)*overlap
        out.append(np.r_[box,score])
    # Keep unmatched high-res evidence; low-res singletons are downweighted
    # only when their input-space height is small.
    for j,b in enumerate(high):
        if j not in hi:out.append(b.copy())
    for i,a in enumerate(low):
        if i not in li:
            b=a.copy();b[4]*=r[i]
            if b[4]>=.01:out.append(b)
    return nms(out)

def run(a):
    import cv2,torch
    from ultralytics import YOLO
    from railbench_transfer import build_plan,open_archive,LOCKED_PLAN_SHA
    from run_remaining_groups import LARGE_SHA
    from run_support_shard import sha
    from dual_infer import prepare,unpack
    from dense_rank import fp_types
    from run_dual_head import direct_counts
    from support_shards import atomic,digest
    torch.set_num_threads(2);cv2.setNumThreads(2)
    assert sha(a.weights)==LARGE_SHA
    model=YOLO(str(a.weights)).model.float().eval()
    for par in model.parameters():par.requires_grad_(False)
    plan=json.loads(a.plan.read_text());assert digest(plan)==LOCKED_PLAN_SHA
    prev=json.loads(a.previous.read_text());assert prev['status']=='COMPLETE' and prev['plan_sha']==LOCKED_PLAN_SHA
    assert prev['ids']==prev['done']==plan['shards'][a.index]['ids']
    out=dict(status='INCOMPLETE',plan_sha=LOCKED_PLAN_SHA,shard=a.index,ids=prev['ids'],done=[],groups={},timing_seconds={},pixels=PIXELS,grid=list(GRID),weights_sha=LARGE_SHA,
             scope='Exploratory development on already inspected RAIL-BENCH cohort; not a new independent test.')
    atomic(a.output,out)
    def infer(im,size):
        X,meta=prepare([im],size)
        return unpack(model(X)[0],meta,size)[0],meta[0]
    f=open_archive(3500)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:
            p,ss=build_plan(z);assert p==plan
            rows=ss[a.index]
            for i in range(0,len(rows),4):
                batch=rows[i:i+4];f.prefetch(z,[r['info'] for r in batch])
                for r in batch:
                    im=cv2.imdecode(np.frombuffer(z.read(r['info']),np.uint8),cv2.IMREAD_COLOR)
                    assert im is not None and im.shape[:2]==(r['height'],r['width'])
                    with torch.no_grad():
                        predictions={};times={}
                        for size in (*SIZES,BASE_SIZE):
                            t=time.monotonic();q,meta=infer(im,size);times['full'+str(size)]=time.monotonic()-t
                            predictions['full'+str(size)]=q
                            if size==SIZES[0]:scale=meta[3]
                        for mode in ('union','uniform','proposed'):
                            t=time.monotonic();predictions[mode]=fuse(predictions['full896'],predictions['full1536'],scale,mode)
                            times[mode]=times['full896']+times['full1536']+time.monotonic()-t
                    g=out['groups'].setdefault(r['group'],{})
                    for m,b in predictions.items():
                        v=g.setdefault(m,dict(frames=0,gt=0,grid=[[0,0] for _ in GRID],fixed={}))
                        v['frames']+=1;v['gt']+=len(r['gt'])
                        counts=np.asarray([direct_counts(r['gt'],b[b[:,4]>=t]) for t in GRID],int)
                        v['grid']=(np.asarray(v['grid'])+counts).tolist()
                        for t in (.25,.4):
                            c=dict(fp_types(r['gt'],b[b[:,4]>=t]),gt=len(r['gt']),frames=1)
                            merge(v['fixed'].setdefault(str(t),{}),c)
                        out['timing_seconds'][m]=out['timing_seconds'].get(m,0.)+times[m]
                    out['done'].append(r['id'])
                    atomic(a.output,out)
                f.blocks.clear()
                print('SCALE_FUSION_PROGRESS',a.index,len(out['done']),len(rows),flush=True)
    finally:f.session.close()
    assert out['ids']==out['done']
    for g,v in out['groups'].items():
        for m in ('full896','full1792'):
            for t,k in ((.25,'larger25'),(.4,'larger40')):
                assert v[m]['fixed'][str(t)]==prev['groups'][g]['larger_'+m]['fixed'][k],('baseline differs',g,m,t)
    out['status']='COMPLETE';atomic(a.output,out)
    print('SCALE_FUSION_COMPLETE',a.index,len(out['done']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True)
    for k in ('plan','previous','weights','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
