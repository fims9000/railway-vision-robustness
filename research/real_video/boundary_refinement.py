"""Frozen single-pass DFL boundary refinement; no score or detector changes.

Development only on the already locked public-train RAIL-BENCH cohort.
Compare unchanged NMS seeds, conventional confidence voting, and
DFL-dispersion weighting with identical support and movement bounds.
"""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np
from scipy.special import softmax
from visual import iou
from railbench_diagnostics import dense_geometry
from quality_features import match_anchors,labels,SIZE
from dense_rank import fp_types
from run_dual_head import direct_counts

GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)
METHODS=('raw','vote','dfl_vote')
PLAN_SHA='648824d4bc2b9213aec85e5a84aa8ca0f226c11bad9731e656c9d4112ef33c17'

def xyxy(a):
    b=np.asarray(a,float).reshape(-1,4).copy()
    b[:,2:]+=b[:,:2]
    return b

def xywh(a):
    b=np.asarray(a,float).reshape(-1,4).copy()
    b[:,2:]-=b[:,:2]
    return b

def edge_variances(reg,strides,sx,sy):
    """Distribution dispersion in squared original-image pixels.
    DFL dispersion is a proxy, not calibrated posterior uncertainty.
    Fixed .25 bin^2 floor prevents arbitrarily large precision weights.
    """
    reg=np.asarray(reg,float)
    strides=np.asarray(strides,float).reshape(-1)
    assert reg.ndim==3 and reg.shape[0]==len(strides) and reg.shape[1:]==(4,16)
    assert np.isfinite(reg).all() and (strides>0).all() and min(sx,sy)>0
    p=softmax(reg,axis=-1);k=np.arange(16,dtype=float)
    mu=(p*k).sum(-1)
    v=(p*(k-mu[...,None])**2).sum(-1)
    return (v+.25)*strides[:,None]**2/np.asarray([sx,sy,sx,sy])**2

def refine(boxes,scores,valid,post,variances,w,h):
    """Exclusive assignment of support to NMS seeds, then boundary voting.
    No extra proposals, no deletion, no confidence modification.
    """
    post=np.asarray(post,float).reshape(-1,5)
    seed,eligible=match_anchors(boxes,scores,valid,post)
    out={m:post.copy() for m in METHODS}
    if not len(seed):return out,dict(candidates=0,with_support=0,changed_vote=0,changed_dfl=0)
    assert len(variances)==len(boxes) and (variances>0).all() and np.isfinite(variances).all()
    # Each candidate may support at most one surviving seed. This avoids
    # sharing a suppressed box between nearby pedestrians.
    overlap=iou(post[:,:4],boxes[eligible])
    owner=overlap.argmax(0)
    pos={int(k):j for j,k in enumerate(eligible)}
    for j,k in enumerate(seed):
        owner[pos[int(k)]]=j
    corners=xyxy(boxes)
    seeds=xyxy(post[:,:4])
    support_count=0;changed={m:0 for m in METHODS[1:]}
    for j,k in enumerate(seed):
        q=np.flatnonzero((owner==j)&(overlap[j]>=.5))
        seedpos=pos[int(k)];assert seedpos in q
        # Keep the seed and at most 31 strongest other hypotheses.
        q=q[q!=seedpos]
        q=q[np.argsort(-scores[eligible[q],0],kind='stable')[:31]]
        q=np.r_[seedpos,q].astype(int)
        idx=eligible[q]
        if len(idx)==1:continue
        support_count+=1
        b=corners[idx];base=scores[idx,0].astype(float)*np.exp(-(1-overlap[j,q])**2/.04)
        assert np.isfinite(base).all() and (base>0).all()
        # Identical local support, robust movement bound and scoring for both.
        weights={'vote':np.broadcast_to(base[:,None],b.shape),
                 'dfl_vote':base[:,None]/variances[idx]}
        width,height=post[j,2:4];bound=.125*np.array([width,height,width,height])
        for m,v in weights.items():
            vote=(b*v).sum(0)/v.sum(0)
            qbox=seeds[j]+np.clip(vote-seeds[j],-bound,bound)
            qbox=np.clip(qbox,[0,0,0,0],[w,h,w,h])
            assert qbox[2]>qbox[0] and qbox[3]>qbox[1]
            out[m][j,:4]=xywh(qbox)[0]
            changed[m]+=int(np.max(np.abs(qbox-seeds[j]))>1e-8)
    for m in METHODS:
        assert out[m].shape==post.shape and np.array_equal(out[m][:,4],post[:,4])
    return out,dict(candidates=len(seed),with_support=support_count,
                    changed_vote=changed['vote'],changed_dfl=changed['dfl_vote'])

def merge(a,b):
    for k,v in b.items():a[k]=a.get(k,0)+v

def counts75(gt,p):
    from railbench_diagnostics import capacity
    tp=capacity(iou(gt[:,2:6],p[:,:4])>=.75)
    return dict(tp=tp,fp=len(p)-tp,fn=len(gt)-tp)

def score_frame(gt,pp):
    out={}
    for m,p in pp.items():
        out[m]={'grid':[],'grid75':[]}
        for t in GRID:
            q=p[p[:,4]>=t]
            out[m]['grid'].append(dict(fp_types(gt,q),frames=1,gt=len(gt)))
            out[m]['grid75'].append(dict(counts75(gt,q),frames=1,gt=len(gt)))
    return out

def main():
    import cv2,torch
    from ultralytics import YOLO
    from dual_infer import prepare,unpack
    from run_support_shard import sha
    from run_remaining_groups import LARGE_SHA
    from railbench_transfer import open_archive
    from quality_development_plan import development_plan
    from support_shards import atomic,digest
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=int,required=True)
    for k in ('plan','weights','reference','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    assert sha(a.weights)==LARGE_SHA
    locked=json.loads(a.plan.read_text());assert digest(locked)==PLAN_SHA
    shard=locked['shards'][a.index];assert shard['role'] in ('tune','challenge')
    prev=json.loads(a.reference.read_text())
    assert prev['status']=='COMPLETE' and prev['plan_sha']==PLAN_SHA and prev['ids']==shard['ids']
    assert prev['weights_sha']==LARGE_SHA
    assert [r['id'] for r in prev['rows']]==shard['ids']
    prior={r['id']:r for r in prev['rows']}
    model=YOLO(str(a.weights)).model.float().eval()
    for par in model.parameters():par.requires_grad_(False)
    head=model.model[-1];assert head.reg_max==16 and head.nc==80
    result=dict(status='INCOMPLETE',plan_sha=PLAN_SHA,shard=a.index,role=shard['role'],ids=shard['ids'],done=[],
                weights_sha=LARGE_SHA,grid=list(GRID),groups={},support={},timing={},
                scope='Development-only frozen geometry refinement. No raw image, coordinate or GT export.')
    atomic(a.output,result)
    f=open_archive(3500)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:
            plan,ss=development_plan(z);assert plan==locked
            rows=ss[a.index]
            for i in range(0,len(rows),2):
                batch=rows[i:i+2];f.prefetch(z,[r['info'] for r in batch])
                for r in batch:
                    im=cv2.imdecode(np.frombuffer(z.read(r['info']),np.uint8),cv2.IMREAD_COLOR)
                    assert im is not None and im.shape[:2]==(r['height'],r['width'])
                    with torch.no_grad():
                        t=time.monotonic();X,meta=prepare([im],SIZE);p,raw=model(X)
                        post=unpack(p,meta,SIZE)[0]
                        result['timing']['baseline']=result['timing'].get('baseline',0.)+time.monotonic()-t
                        # Match exact predictions from prior run, including
                        # candidate scores and GT matching graph. Not new labels.
                        before=prior[r['id']]
                        assert before['gt']==len(r['gt']) and before['group']==r['group']
                        assert np.array_equal(np.asarray(before['score']),post[:,4])
                        y,edges,cat=labels(r['gt'],post)
                        assert edges==before['edges'] and cat==before['category']
                        t=time.monotonic()
                        strides=np.concatenate([np.full(v.shape[-2]*v.shape[-1],SIZE/v.shape[-1]) for v in raw])
                        assert all(v.shape[-2]==v.shape[-1] and SIZE%v.shape[-1]==0 for v in raw)
                        raw=torch.cat([v.flatten(2) for v in raw],dim=2)[0]
                        assert raw.shape==(144,p.shape[-1]) and len(strides)==p.shape[-1]
                        torch.testing.assert_close(raw[64:].sigmoid(),p[0,4:],rtol=1e-5,atol=1e-6)
                        boxes,valid,sc=dense_geometry(p[0].cpu().numpy(),meta[0])
                        reg=raw[:64].T.reshape(-1,4,16).cpu().numpy()
                        _,_,sx,sy,w,h=meta[0]
                        variance=edge_variances(reg,strides,sx,sy)
                        pp,support=refine(boxes,sc,valid,post,variance,w,h)
                        result['timing']['joint_refinement']=result['timing'].get('joint_refinement',0.)+time.monotonic()-t
                    g=result['groups'].setdefault(r['group'],{})
                    for m,v in score_frame(r['gt'],pp).items():
                        q=g.setdefault(m,{k:[{} for _ in GRID] for k in ('grid','grid75')})
                        for k in q:
                            for dest,src in zip(q[k],v[k]):merge(dest,src)
                    merge(result['support'],support);result['done'].append(r['id'])
                    atomic(a.output,result)
                f.blocks.clear()
                print('BOUNDARY_PROGRESS',a.index,len(result['done']),len(rows),flush=True)
    finally:f.session.close()
    assert result['done']==result['ids']
    result['status']='COMPLETE';atomic(a.output,result)
    print('BOUNDARY_COMPLETE',a.index,len(result['done']),flush=True)
if __name__=='__main__':main()
