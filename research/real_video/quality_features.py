"""Frozen high-resolution localization-quality candidate features.

DFL distribution entropy/variance and dense local agreement augment original
class confidence/size. No raw image, bbox coordinates or GT boxes exported.
"""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment
from visual import iou
from railbench_diagnostics import dense_geometry

SIZE=1792
BASE_FEATURES=('logit','log_height','log_width','log_aspect','boundary','class_margin')
FEATURES=BASE_FEATURES+('dfl_entropy','dfl_relative_std','dfl_max_entropy','support_log_count','support_mean_iou','support_score_ratio','support_relative_dispersion')

def match_anchors(boxes,scores,valid,post):
    # NMS returns a subset of decoded anchors, not new geometries.
    indices=np.flatnonzero(valid&(scores[:,0]>.01)&(scores.argmax(1)==0))
    p=np.asarray(post,float).reshape(-1,5)
    result=[]
    for r in p:
        q=indices[np.abs(scores[indices,0]-r[4])<=1e-6]
        assert len(q), 'post-NMS candidate score not in dense output'
        sim=iou(r[:4],boxes[q])[0]
        j=int(np.argmax(sim))
        assert sim[j]>=.999,('anchor geometry mismatch',float(sim[j]))
        result.append(q[j])
    assert len(set(result))==len(result),'duplicate anchor mapping'
    return np.asarray(result,dtype=int),indices

def distribution_features(logits):
    # [candidate, 4 edges, reg_max] raw DFL logits.
    v=np.asarray(logits,dtype=float)
    assert v.ndim==3 and v.shape[1]==4 and v.shape[2]>1 and np.isfinite(v).all()
    p=softmax(v,axis=-1);bins=np.arange(p.shape[-1],dtype=float)
    mean=(p*bins).sum(-1)
    var=(p*(bins-mean[...,None])**2).sum(-1)
    entropy=-(p*np.log(np.maximum(p,1e-12))).sum(-1)/np.log(p.shape[-1])
    rel=np.sqrt(var.sum(-1))/np.maximum(mean.sum(-1),1.)
    return np.column_stack((entropy.mean(-1),rel,entropy.max(-1)))

def candidate_features(pred,reg,post,meta):
    boxes,valid,sc=dense_geometry(pred,meta)
    idx,eligible=match_anchors(boxes,sc,valid,post)
    assert reg.shape[0]==len(boxes) and reg.shape[1]==4
    if not len(idx):return np.empty((0,len(FEATURES)),float)
    dfl=distribution_features(reg[idx]);rows=[];_,_,sx,sy,w,h=meta
    for j,(k,r) in enumerate(zip(idx,post)):
        p=float(np.clip(r[4],1e-6,1-1e-6));logit=np.log(p/(1-p))
        b=r[:4];bw=max(1.,b[2]*sx);bh=max(1.,b[3]*sy)
        boundary=float(b[0]<1 or b[1]<1 or b[0]+b[2]>w-1 or b[1]+b[3]>h-1)
        competitor=float(sc[k,1:].max());margin=p-competitor
        ov=iou(b,boxes[eligible])[0];s=eligible[ov>=.3]
        assert k in s
        order=np.argsort(-sc[s,0],kind='stable')[:32];s=s[order]
        weights=np.maximum(sc[s,0].astype(float),1e-6)
        o=iou(b,boxes[s])[0];support=np.average(o,weights=weights)
        a=boxes[s].copy();a[:,:2]+=a[:,2:]/2
        norm=np.maximum(np.array([b[2],b[3],b[2],b[3]]),1.)
        mu=np.average(a,weights=weights,axis=0)
        spread=float(np.sqrt(np.average(((a-mu)/norm)**2,weights=weights,axis=0).mean()))
        rows.append([logit,np.log(bh),np.log(bw),np.log(bw/bh),boundary,margin,*dfl[j],
                     np.log1p(len(s)),support,float(np.mean(weights)/max(p,1e-6)),spread])
    x=np.asarray(rows,float)
    assert x.shape==(len(post),len(FEATURES)) and np.isfinite(x).all()
    return x

def labels(gt,post):
    sim=iou(gt[:,2:6],post[:,:4]);ok=sim>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    y=np.zeros(len(post),int)
    for a,b in zip(i,j):
        if ok[a,b]:y[b]=1
    # Export only derived matching feasibility, not coordinates or exact IoU.
    cat=np.where(sim.max(0,initial=0)>=.5,2,np.where(sim.max(0,initial=0)>=.1,1,0))
    return y.tolist(),[np.flatnonzero(row).tolist() for row in ok],cat.tolist()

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
    for k in ('plan','weights','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    assert sha(a.weights)==LARGE_SHA
    m=YOLO(str(a.weights)).model.float().eval()
    for par in m.parameters():par.requires_grad_(False)
    head=m.model[-1];assert head.reg_max==16 and head.nc==80
    locked=json.loads(a.plan.read_text());record=locked['shards'][a.index]
    out=dict(status='INCOMPLETE',plan_sha=digest(locked),shard=a.index,role=record['role'],ids=record['ids'],
             weights_sha=LARGE_SHA,features=list(FEATURES),rows=[],timing=0.,
             scope='Non-coordinate derived scalar features and match-feasibility only; no raw image/labels.')
    atomic(a.output,out)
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
                        t=time.monotonic();X,meta=prepare([im],SIZE)
                        p,raw=m(X);post=unpack(p,meta,SIZE)[0]
                        raw=torch.cat([v.flatten(2) for v in raw],dim=2)[0]
                        assert raw.shape==(144,p.shape[-1])
                        torch.testing.assert_close(raw[64:].sigmoid(),p[0,4:],rtol=1e-5,atol=1e-6)
                        reg=raw[:64].T.reshape(-1,4,16).cpu().numpy()
                        x=candidate_features(p[0].cpu().numpy(),reg,post,meta[0])
                        out['timing']+=time.monotonic()-t
                    y,edges,cat=labels(r['gt'],post)
                    out['rows'].append(dict(id=r['id'],group=r['group'],gt=len(r['gt']),score=post[:,4].tolist(),
                        x=x.tolist(),y=y,edges=edges,category=cat))
                    atomic(a.output,out)
                f.blocks.clear()
                print('QUALITY_FEATURE_PROGRESS',a.index,len(out['rows']),len(rows),flush=True)
    finally:f.session.close()
    assert [r['id'] for r in out['rows']]==out['ids']
    out['status']='COMPLETE';atomic(a.output,out)
    print('QUALITY_FEATURE_COMPLETE',a.index,len(out['rows']),flush=True)
if __name__=='__main__':main()
