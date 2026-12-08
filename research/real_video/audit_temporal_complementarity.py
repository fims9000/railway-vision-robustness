"""Paired object-level audit of existing temporal development experiments.

No changes to detector, thresholds, or source frames. GT is used AFTER
inference for diagnostics only. Outputs only aggregate counts, checksums.
"""
import argparse,json,hashlib,time,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import cv2,numpy as np,torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from temporal_features_fuzzy import TemporalDetector,METHODS,GRID,SIZE,optical,level_alignment,warp,memberships
from run_temporal_fuzzy import metric,mot_record_generator
from temporal_fuzzy_plan import open_source,build
from run_mrsi import read_label
from support_shards import atomic,digest
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from visual import iou

METHOD_SUBSET=METHODS[1:]
# Selected diagnostic scenes already inspected in prior development.
# Scene 02 has the small-object support. 09 and 10 had different effects.
MOT_GROUPS=('02','09','10')
RAIL_GROUPS=('7.12','7.19','7.24','8.3','7.11','8.6')

def matches(gt,p,meta):
    yes=(gt[:,6]>0)&(gt[:,7]==1)
    no=((gt[:,6]<=0)&(gt[:,7]==1))|np.isin(gt[:,7],[2,7,8,12])
    valid=gt[yes];ignore=gt[no,2:6]
    sim=iou(valid[:,2:6],p[:,:4]);ok=sim>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    hit_i=i[ok[i,j]];hit_j=j[ok[i,j]]
    hit=np.zeros(len(valid),bool);hit[hit_i]=True
    fp=np.ones(len(p),bool);fp[hit_j]=False
    skip=~ok.any(0)&(iou(ignore,p[:,:4]).max(0,initial=0)>=.5)
    fp &= ~skip
    small=valid[:,5]*meta[3]<32
    return valid,hit,fp,small

def cross_count(a,b):
    if not len(a) or not len(b):return 0
    sim=iou(a[:,:4],b[:,:4]);ok=sim>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    return int(ok[i,j].sum())

def paired(gt,raw,other,meta,t0,t1,previous_hits=None):
    a=raw[raw[:,4]>=t0];b=other[other[:,4]>=t1]
    valid,x,fp1,small=matches(gt,a,meta);valid2,y,fp2,small2=matches(gt,b,meta)
    assert np.array_equal(valid,valid2) and np.array_equal(small,small2)
    both=x&y;gain=~x&y;loss=x&~y;none=~x&~y
    _,u,_,_=matches(gt,np.vstack((a,b)),meta)
    _,lx,_,_=matches(gt,raw,meta);_,ly,_,_=matches(gt,other,meta)
    _,lu,_,_=matches(gt,np.vstack((raw,other)),meta)
    common_fp=cross_count(a[fp1],b[fp2])
    q=Counter(gt=len(x),raw_tp=int(x.sum()),other_tp=int(y.sum()),both=int(both.sum()),gain=int(gain.sum()),
        loss=int(loss.sum()),neither=int(none.sum()),raw_fp=int(fp1.sum()),other_fp=int(fp2.sum()),
        fp_common=common_fp,fp_removed=int(fp1.sum())-common_fp,fp_added=int(fp2.sum())-common_fp,
        union_oracle_tp=int(u.sum()),raw_low_oracle_tp=int(lx.sum()),other_low_oracle_tp=int(ly.sum()),
        union_low_oracle_tp=int(lu.sum()),small_gt=int(small.sum()),small_raw=int((small&x).sum()),
        small_other=int((small&y).sum()),small_union_low=int((small&lu).sum()),small_raw_low=int((small&lx).sum()),
        small_gain=int((small&gain).sum()),small_loss=int((small&loss).sum()),frames=1)
    if previous_hits is not None:
        prior=np.asarray([previous_hits.get(int(k),False) for k in valid[:,1]],bool)
        q.update(previous_raw_hit=int(prior.sum()),previous_raw_hit_current_miss=int((prior&~x).sum()),
            previous_raw_hit_recovered=int((prior&gain).sum()))
    assert q['raw_tp']+q['gain']-q['loss']==q['other_tp']
    assert q['raw_fp']+q['fp_added']-q['fp_removed']==q['other_fp']
    assert q['both']+q['gain']+q['loss']+q['neither']==q['gt']
    return q

def object_gate(maps,b,meta,size):
    """Descriptive best-supported native feature cell in the annotated box.
    Nearest center when no cell center lies inside a small bbox. Never used
    to make a prediction. Coarse cells can include surrounding context."""
    x,y,sx,sy,_,_=meta
    x0=x+b[0]*sx;y0=y+b[1]*sy;x1=x+(b[0]+b[2])*sx;y1=y+(b[1]+b[3])*sy
    best=None
    for level,arr in enumerate(maps):
        _,h,w=arr.shape;dx=size/w;dy=size/h
        xs=(np.arange(w)+.5)*dx;ys=(np.arange(h)+.5)*dy
        ii=np.flatnonzero((xs>=x0)&(xs<=x1));jj=np.flatnonzero((ys>=y0)&(ys<=y1))
        if not len(ii):ii=np.array([np.argmin(np.abs(xs-(x0+x1)/2))])
        if not len(jj):jj=np.array([np.argmin(np.abs(ys-(y0+y1)/2))])
        v=arr[:,jj[:,None],ii[None,:]].reshape(4,-1)
        r=v.min(0);k=int(r.argmax());q=v[:,k]
        z=(float(r[k]),level,q)
        if best is None or z[0]>best[0]:best=z
    return best

def gate_maps(current,prev,diag):
    # Recompute only the deterministic evidence maps from already-extracted
    # raw features. Verify against original fusion diagnostics; no extra YOLO
    # inference and no changes to raw/temporal predictions.
    a=optical(current['gray'],prev['gray'],current['mask'],prev['mask'])
    sums=Counter();maps=[]
    for cur,old,p,oldp in zip(current['features'],prev['features'],current['p'],prev['p']):
        grid,q,v=level_alignment(*a,cur.shape[-2:])
        cos,prior,need,align=memberships(cur,warp(old,grid),p,warp(oldp,grid),q,v)
        z=torch.cat((align,cos,prior,need),1)[0].cpu().numpy()
        r=z.min(0);sums.update(sum_weight=float(r.sum(dtype=np.float64)),cells=r.size,positive=int((r>0).sum()))
        maps.append(z)
    d=diag['fuzzy_min']
    # Numerical sums can differ by FP32 reduction order; exact positivity and
    # bounded aggregate tolerance verify the recomputation instead.
    assert sums['cells']==d['cells'] and sums['positive']==d['positive']
    assert np.isclose(sums['sum_weight'],d['sum_weight'],rtol=1e-5,atol=1e-5)
    return maps

def summarize_gates(maps,gt,pp,meta,size):
    valid,hit,_,small=matches(gt,pp['raw'][pp['raw'][:,4]>=.4],meta)
    _,fused,_,_=matches(gt,pp['fuzzy_min'][pp['fuzzy_min'][:,4]>=.4],meta)
    out={}
    for i,b in enumerate(valid):
        r,level,q=object_gate(maps,b[2:6],meta,size)
        role='raw_hit' if hit[i] else 'raw_miss'
        labels=['all',role,'small' if small[i] else 'not_small']
        if not hit[i] and fused[i]:labels.append('recovered')
        if hit[i] and not fused[i]:labels.append('lost')
        for k in labels:
            c=out.setdefault(k,Counter());c.update(n=1,weight_sum=r,align_sum=float(q[0]),cos_sum=float(q[1]),prior_sum=float(q[2]),need_sum=float(q[3]))
            c.update(ge10=int(r>=.1),ge25=int(r>=.25),ge50=int(r>=.5))
            c['bottleneck_'+('align','cos','prior','need')[int(q.argmin())]]+=1
            c['level_'+str(level)]+=1
    return out

@torch.inference_mode()
def run_clip(det,records,reference,policy,has_ids):
    det.reset();prev_hit={};last=None;res={m:{k:Counter() for k in ('fixed40','strict')} for m in METHOD_SUBSET}
    totals={m:Counter() for m in METHODS};gates={};ids=[];elapsed=Counter();context=0
    for key,im,gt,identity in records:
        if last is not None and key!=last+1:det.reset();prev_hit={}
        old=det.previous
        pp,meta,sec,diag,used=det.step(im)
        elapsed.update(sec);ids.append(identity);context+=int(used)
        for m,p in pp.items():
            o,_=metric(gt,p[p[:,4]>=.4],meta,has_ids);totals[m].update(o)
        for m in METHOD_SUBSET:
            for tag,t0,t1 in [('fixed40',.4,.4),('strict',policy['raw']['strict']['threshold'],policy[m]['strict']['threshold'])]:
                q=paired(gt,pp['raw'],pp[m],meta,t0,t1,prev_hit if has_ids and used else None)
                res[m][tag].update(q)
        if used:
            assert old is not None
            m=gate_maps(det.previous,old,diag)
            for k,q in summarize_gates(m,gt,pp,meta,det.size).items():gates.setdefault(k,Counter()).update(q)
        if has_ids:
            v,h,_,_=matches(gt,pp['raw'][pp['raw'][:,4]>=.4],meta)
            prev_hit={int(x):bool(y) for x,y in zip(v[:,1],h)}
        last=key
    assert ids==reference['identity'] and context==reference['contexts']
    # Verify original metric replay rather than selecting favorable reruns.
    replay={}
    for m in METHODS:
        old=reference['curves'][m][GRID.index(.4)]
        replay[m]={k:dict(previous=old[k],actual=totals[m][k]) for k in ('tp','fp','fn','gt','small_gt','small_tp','ignored') if old[k]!=totals[m][k]}
    return dict(clip=reference['clip'],frames=len(ids),contexts=context,identity_sha=digest(ids),replay_exact=not any(replay.values()),replay_differences=replay,
        pairs=res,gates=gates,timing=elapsed)

def mot_records(args,reference,det,policy):
    from trackers import download_dataset
    from run_visual import mot_frames
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(args.root))
    root=args.root/'mot17'/'val';files=mot_frames(root,args.group)
    g=np.loadtxt(root/f'MOT17-{args.group}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
    result=[]
    for c in reference['clips']:
        keys=[v['index'] for v in c['identity']]
        q=run_clip(det,mot_record_generator(files,g,keys),c,policy,True)
        result.append(q);print('PAIR_CLIP',args.group,c['clip'],q['frames'],q['replay_exact'],flush=True)
    return result

def mrsi_records(args,reference,det,policy):
    plan=json.loads(args.plan.read_text());file,f=open_source(args.group,1500)
    try:
        with zipfile.ZipFile(f) as z:
            p,clips,info=build(z,file['checksum']);assert p==plan
            results=[]
            for c,ref in zip(clips[args.group],reference['clips']):
                def records():
                    for k in range(0,len(c['rows']),2):
                        rr=c['rows'][k:k+2];f.prefetch(z,[info[x] for _,p,i in rr for x in (p,i)])
                        for index,p,i in rr:
                            b=z.read(i);ann=z.read(p);gt,_,size=read_label(ann)
                            im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
                            assert im is not None and (im.shape[1],im.shape[0])==size
                            yield index,im,gt,dict(id=digest([p,i]),image_sha=hashlib.sha256(b).hexdigest(),label_sha=hashlib.sha256(ann).hexdigest(),index=index)
                        f.blocks.clear()
                q=run_clip(det,records(),ref,policy,False);results.append(q)
                print('PAIR_CLIP',args.group,ref['clip'],q['frames'],q['replay_exact'],flush=True)
            return results
    finally:f.session.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('mrsi','mot17'),required=True);p.add_argument('--group',required=True)
    for k in ('reference','plan','policy','weights','root','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    ref=json.loads(a.reference.read_text());pol=json.loads(a.policy.read_text())
    assert ref['status']=='COMPLETE' and ref['frozen_verified'] and ref['dataset']==a.dataset and ref['group']==a.group
    assert ref['weights_sha']==pol['weights_sha']==sha(a.weights)==LARGE_SHA
    assert ref['grid']==pol['grid']==list(GRID)
    if a.dataset=='mrsi':
        assert a.group in RAIL_GROUPS and ref['plan_sha']==pol['plan_sha']==digest(json.loads(a.plan.read_text()))
    else:assert a.group in MOT_GROUPS
    model=YOLO(str(a.weights)).model.float().eval()
    before={n:v.detach().clone() for n,v in model.state_dict().items()};det=TemporalDetector(model)
    clips=mrsi_records(a,ref,det,pol['policy']) if a.dataset=='mrsi' else mot_records(a,ref,det,pol['policy'])
    assert all(torch.equal(v,before[n]) for n,v in model.state_dict().items())
    assert len(clips)==len(ref['clips'])
    out=dict(status='COMPLETE',dataset=a.dataset,group=a.group,weights_sha=LARGE_SHA,reference_sha=digest(ref),policy_sha=digest(pol),clips=clips,
        exact_metric_replay=all(c['replay_exact'] for c in clips),frozen_verified=True,
        scope='Previously observed development groups, selected for mechanistic diagnosis; no parameter selection. Oracle unions use GT only for diagnostic capacity, not achievable deployment metrics.')
    atomic(a.output,out)
    print('PAIR_COMPLETE',a.dataset,a.group,sum(c['frames'] for c in clips),out['exact_metric_replay'],flush=True)
if __name__=='__main__':main()
