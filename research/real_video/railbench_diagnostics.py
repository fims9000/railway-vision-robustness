"""Exact nested matching-capacity audit of the frozen external cohort.

Not training, selection, threshold adaptation, or independent replication.
All published counts must equal the original frozen-transfer shard.
"""
import argparse,json,time,zipfile
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from visual import iou

FLOOR=.01
SIZE=896
STAGES=('geometry','person_score','person_winner','post_nms','fixed')
MODELS=('raw','larger','neck','M3score','M2b','M6','M7')
DIAGNOSTIC=('M6_uncorrected','M7_uncorrected')

def capacity(edges):
    """Maximum number of one-to-one matches, independent of confidence order."""
    e=np.asarray(edges,dtype=bool)
    assert e.ndim==2
    if not e.shape[0] or not e.shape[1]:return 0
    e=e[:,e.any(0)]
    if not e.shape[1]:return 0
    return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(e),perm_type='column')>=0))

def dense_geometry(pred,meta):
    """Restore the same xyxy->xywh arithmetic as NMS and unpack.
    Preserve candidate index identity; filter coordinates, never scores.
    """
    p=np.asarray(pred,dtype=np.float32)
    assert p.ndim==2 and p.shape[0]==84 and np.isfinite(p).all()
    xy=p[:2].T;wh=p[2:4].T
    lo=xy-wh/2;hi=xy+wh/2
    a=np.column_stack((lo,hi-lo)).astype(float)
    x,y,sx,sy,w,h=meta
    assert sx>0 and sy>0 and w>0 and h>0
    a[:,0]=(a[:,0]-x)/sx;a[:,1]=(a[:,1]-y)/sy
    a[:,2]/=sx;a[:,3]/=sy
    valid=np.isfinite(a).all(1)&(a[:,2:]>0).all(1)
    end=np.clip(a[:,:2]+a[:,2:],[0,0],[w,h])
    a[:,:2]=np.clip(a[:,:2],[0,0],[w,h]);a[:,2:]=end-a[:,:2]
    valid &= (a[:,2:]>0).all(1)
    scores=p[4:].T
    assert np.all((scores>=0)&(scores<=1))
    return a,valid,scores

def stages(pred,gt,post,meta,points):
    """Nested capacity differences: not causal assignment to individual GTs.
    person_winner matches the single-label NMS classes=[0] condition.
    post_nms loss includes candidate/output caps, not only suppression.
    """
    g=np.asarray(gt,dtype=float).reshape(-1,9)[:,2:6]
    post=np.asarray(post,dtype=float).reshape(-1,5)
    b,valid,scores=dense_geometry(pred,meta)
    assert all(t>=FLOOR for t in points.values())
    s=iou(g,b[valid]);sc=scores[valid]
    person=sc[:,0]>FLOOR
    winner=person&(sc.argmax(1)==0)
    pe=iou(g,post[:,:4])>=.5
    geom=s>=.5
    pre_person=geom[:,person];pre_winner=geom[:,winner]
    common={'geometry':geom,'person_score':pre_person,'person_winner':pre_winner,'post_nms':pe}
    heights=g[:,3]*meta[3]
    strata={'small_h32':heights<32,'medium_h32_96':(heights>=32)&(heights<96),'large_h96':heights>=96}
    out={}
    for name,t in points.items():
        fixed=pe[:,post[:,4]>=t]
        ed=dict(common,fixed=fixed)
        c={k:capacity(v) for k,v in ed.items()}
        n={k:int(v.any(1).sum()) for k,v in ed.items()}
        assert len(g)>=c['geometry']>=c['person_score']>=c['person_winner']>=c['post_nms']>=c['fixed'],('capacity chain',c)
        assert len(g)>=n['geometry']>=n['person_score']>=n['person_winner']>=n['post_nms']>=n['fixed'],('coverage chain',n)
        assert all(c[k]<=n[k] for k in STAGES)
        losses=dict(no_geometric_match=len(g)-c['geometry'],score_floor=c['geometry']-c['person_score'],other_class_winner=c['person_score']-c['person_winner'],nms_and_caps=c['person_winner']-c['post_nms'],working_threshold=c['post_nms']-c['fixed'])
        assert sum(losses.values())==len(g)-c['fixed']
        sizes={}
        for label,mask in strata.items():
            sizes[label]=dict(gt=int(mask.sum()),geometry75=int(((s>=.75).any(1)&mask).sum()),coverage={k:int((v.any(1)&mask).sum()) for k,v in ed.items()})
        out[name]=dict(gt=len(g),frames=1,capacity=c,coverage=n,losses=losses,
            size_coverage=sizes,candidates=dict(geometry=int(valid.sum()),person_score=int(person.sum()),person_winner=int(winner.sum()),post_nms=len(post),fixed=int((post[:,4]>=t).sum())))
    return out

def merge(a,b):
    for k,v in b.items():
        if isinstance(v,dict):merge(a.setdefault(k,{}),v)
        else:a[k]=a.get(k,0)+v
    return a

def read_json(p):return json.loads(Path(p).read_text())

def main():
    import cv2,torch
    from railbench_transfer import build_plan,open_archive,LOCKED_PLAN_SHA,load_joint_models,THRESHOLDS
    from support_shards import atomic,digest
    from dual_infer import prepare,unpack
    from joint_rank import forward_raw
    from dense_rank import capture,fp_types
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=int,required=True)
    for k in ('plan','weights','joint','reference','dense','calibration','previous','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(2)
    locked=read_json(a.plan);assert digest(locked)==LOCKED_PLAN_SHA
    previous=read_json(a.previous)
    assert previous['status']=='COMPLETE' and previous['plan_sha']==LOCKED_PLAN_SHA and previous['shard']==a.index
    assert previous['ids']==previous['done']==locked['shards'][a.index]['ids']
    assert digest(previous['thresholds'])==digest(THRESHOLDS)
    models=load_joint_models(a);assert set(models)==set(MODELS)
    points={m:{k:t for k,(mm,t) in THRESHOLDS.items() if mm==m} for m in MODELS}
    points['M6_uncorrected']={'M6_uncorrected_pooled':THRESHOLDS['M6_pooled'][1]}
    points['M7_uncorrected']={'M7_uncorrected_pooled':THRESHOLDS['M7_pooled'][1]}
    out=dict(status='INCOMPLETE',plan_sha=LOCKED_PLAN_SHA,shard=a.index,ids=previous['ids'],done=[],groups={},fixed={},previous_sha=digest(previous),
        scope='Post-hoc frozen diagnosis; nested matching capacity, not objectwise causal attribution or external model selection.')
    atomic(a.output,out)
    f=open_archive(3500)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:
            plan,ss=build_plan(z);assert plan==locked
            rows=ss[a.index]
            for i in range(0,len(rows),4):
                batch=rows[i:i+4];f.prefetch(z,[r['info'] for r in batch]);ims=[]
                for r in batch:
                    im=cv2.imdecode(np.frombuffer(z.read(r['info']),np.uint8),cv2.IMREAD_COLOR)
                    assert im is not None and im.shape[:2]==(r['height'],r['width'])
                    ims.append(im)
                f.blocks.clear()
                X,meta=prepare(ims,SIZE)
                with torch.no_grad():
                    for m,(net,c) in models.items():
                        extra={}
                        if m=='M3score':
                            p,fe,lo,_=capture(net,X);pred=c.correct(p,fe,lo)
                        elif c is None:pred=net(X)[0]
                        else:
                            pred,_,original,*_=forward_raw(net,X,c)
                            assert torch.equal(pred[:,:4],original[:,:4])
                            extra[m+'_uncorrected']=original
                        for kind,q in {m:pred,**extra}.items():
                            bb=unpack(q,meta,SIZE)
                            for j,r in enumerate(batch):
                                ds=stages(q[j].cpu().numpy(),r['gt'],bb[j],meta[j],points[kind])
                                for name,stats in ds.items():
                                    t=points[kind][name];ct=fp_types(r['gt'],bb[j][bb[j][:,4]>=t])
                                    assert stats['capacity']['fixed']==ct['tp']
                                    merge(out['groups'].setdefault(r['group'],{}).setdefault(name,{}),stats)
                                    if kind in MODELS:merge(out['fixed'].setdefault(r['group'],{}).setdefault(name,{}),dict(ct,gt=len(r['gt']),frames=1))
                out['done'].extend(r['id'] for r in batch);atomic(a.output,out)
                print('DENSE_EXTERNAL_PROGRESS',a.index,len(out['done']),len(rows),flush=True)
    finally:f.session.close()
    assert out['done']==out['ids']
    assert out['fixed']==previous['groups'],'rerun differs from frozen external metrics'
    out['status']='COMPLETE';atomic(a.output,out)
    print('DENSE_EXTERNAL_COMPLETE',a.index,len(out['done']),flush=True)
if __name__=='__main__':main()
