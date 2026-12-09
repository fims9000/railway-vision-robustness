"""Frozen pose-supervised proposal complementarity, development only.

No fusion, fitted thresholds, raw image exports or new final evaluation.
The pose branch is evaluated as a person detector; keypoints are NOT used
to gate scores. Oracle unions are capacity upper bounds, not predictions.
"""
import argparse,hashlib,json,math,time,zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from visual import iou
from railbench_diagnostics import capacity,merge

SIZE=1792
GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.65,.8,.9,1.01)
METHODS=('raw','flip','pose')
POSE_URL='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-pose.pt'
POSE_BYTES=23513657
POSE_ASSET=195719451
RAW_SHA='1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a'
RAW_URL='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt'
RAW_BYTES=22588772
PLAN_SHA='fee108d0c08e0c0fdf11b9e08e2a5d362e0ff9b8c9872eb67735d59d1879ea2e'

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def atomic(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)

def download(url,p,n):
    import requests
    p=Path(p)
    if p.is_file():
        assert p.stat().st_size==n
        return sha(p)
    tmp=p.with_suffix('.tmp')
    try:
        with requests.get(url,stream=True,timeout=(20,90)) as r:
            r.raise_for_status()
            assert int(r.headers.get('Content-Length') or n)==n
            size=0;h=hashlib.sha256()
            with tmp.open('wb') as f:
                for b in r.iter_content(2**20):
                    if not b:continue
                    size+=len(b);assert size<=n
                    h.update(b);f.write(b)
            assert size==n and zipfile.is_zipfile(tmp)
        tmp.replace(p)
        return h.hexdigest()
    finally:tmp.unlink(missing_ok=True)

def get_weights(raw,pose,receipt=None):
    assert download(RAW_URL,raw,RAW_BYTES)==RAW_SHA
    p=download(POSE_URL,pose,POSE_BYTES)
    z=dict(raw_sha=RAW_SHA,pose_sha=p,pose_asset=POSE_ASSET,pose_url=POSE_URL,pose_bytes=POSE_BYTES)
    if receipt is not None:assert z==receipt,'pose checkpoint differs from initial receipt'
    return z

def person_tensor(p,pose):
    # YOLOv8 Pose output has 4 xywh + 1 class + 17*3 keypoint entries.
    # Strip extra keypoint channels before the same single-class NMS.
    assert p.ndim==3 and p.shape[1]==(56 if pose else 84)
    return p[:,:5,:].contiguous() if pose else p

def edges(gt,p,t=.5):
    return iou(gt[:,2:6],p[:,:4])>=t

def curve(gt,p):
    return [[int(n),int((p[:,4]>=t).sum())-int(n)]
        for t in GRID for n in [capacity(edges(gt,p[p[:,4]>=t]))]]

def stratum(gt,scale):
    h=gt[:,5]*scale
    return dict(all=np.ones(len(gt),bool),small1792=h<32,small896=h<64)

def paired_capacity(a,b,mask):
    # Marginal coverage is unique GT with at least one matchable proposal;
    # cardinality is one-to-one assignment, which may change between views.
    a,b=a[mask],b[mask]
    x,y=a.any(1),b.any(1)
    ca,cb,cu=capacity(a),capacity(b),capacity(np.concatenate((a,b),1))
    q=dict(gt=len(x),raw=ca,other=cb,union=cu,union_gain=cu-ca,
        raw_covered=int(x.sum()),other_covered=int(y.sum()),
        unique_other=int((~x&y).sum()),unique_raw=int((x&~y).sum()),both=int((x&y).sum()),neither=int((~x&~y).sum()))
    assert ca<=cu<=len(x) and cb<=cu
    assert q['unique_raw']+q['unique_other']+q['both']+q['neither']==q['gt']
    return q

def score_frame(gt,pp,meta):
    from dense_rank import fp_types
    assert set(pp)==set(METHODS)
    out=dict(frames=1,gt=len(gt),curves={m:curve(gt,pp[m]) for m in METHODS},fixed={},pairs={})
    masks=stratum(gt,meta[3])
    for m in METHODS:
        out['fixed'][m]={str(t):dict(fp_types(gt,pp[m][pp[m][:,4]>=t]),gt=len(gt),frames=1) for t in (.25,.4)}
    for t in (.01,.4):
        for iou_t in (.5,.75):
            a=edges(gt,pp['raw'][pp['raw'][:,4]>=t],iou_t)
            for m in ('flip','pose'):
                b=edges(gt,pp[m][pp[m][:,4]>=t],iou_t)
                out['pairs'].setdefault(str(t),{}).setdefault(str(iou_t),{})[m]={k:paired_capacity(a,b,v) for k,v in masks.items()}
    return out

def add_stats(dest,src):
    for k,v in src.items():
        if isinstance(v,dict):add_stats(dest.setdefault(k,{}),v)
        elif isinstance(v,list):
            a=np.asarray(v,dtype=int);b=np.asarray(dest.get(k,np.zeros_like(a)),dtype=int)
            assert a.shape==b.shape;dest[k]=(a+b).tolist()
        else:dest[k]=dest.get(k,0)+v

def replay_check(r,previous):
    assert r['ids']==r['done']==previous['ids']==previous['done']
    assert previous['plan_sha']==r['plan_sha']==PLAN_SHA
    assert set(r['groups'])==set(previous['groups'])
    for g,v in r['groups'].items():
        old=previous['groups'][g]['larger_full1792']
        assert v['curves']['raw']==old['grid'],('raw threshold curve changed',g)
        for t,k in ((.25,'larger25'),(.4,'larger40')):
            assert v['fixed']['raw'][str(t)]==old['fixed'][k],('raw fixed metrics changed',g)

def score(a):
    import cv2,torch
    from ultralytics import YOLO
    from railbench_transfer import build_plan,open_archive,LOCKED_PLAN_SHA
    from dual_infer import prepare,unpack
    from run_dual_head import unpack_flip
    torch.set_num_threads(2);cv2.setNumThreads(2)
    receipt=json.loads(a.receipt.read_text())
    get_weights(a.raw,a.pose,receipt)
    raw=YOLO(str(a.raw),task='detect').model.float().eval()
    pose=YOLO(str(a.pose),task='pose').model.float().eval()
    assert raw.model[-1].nc==80 and pose.model[-1].nc==1
    assert list(pose.model[-1].kpt_shape)==[17,3]
    assert list(map(int,raw.model[-1].stride))==list(map(int,pose.model[-1].stride))==[8,16,32]
    models={'raw':raw,'pose':pose}
    for model in models.values():
        for par in model.parameters():par.requires_grad_(False)
    before={k:{n:v.detach().clone() for n,v in model.state_dict().items()} for k,model in models.items()}
    locked=json.loads(a.plan.read_text());old=json.loads(a.previous.read_text())
    assert digest(locked)==LOCKED_PLAN_SHA==PLAN_SHA
    assert old['status']=='COMPLETE' and old['shard']==a.index and old['plan_sha']==PLAN_SHA
    ids=locked['shards'][a.index]['ids'];assert ids==old['ids']==old['done']
    out=dict(status='INCOMPLETE',plan_sha=PLAN_SHA,reference_sha=digest(old),weight_receipt=receipt,grid=GRID,
        shard=a.index,ids=ids,done=[],groups={},timing={},image_sha=[],
        scope='Previously inspected public-train RAIL-BENCH development; no new final data, no combined detector.')
    atomic(a.output,out)
    f=open_archive(3500)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:
            p,ss=build_plan(z);assert p==locked
            rows=ss[a.index]
            for i in range(0,len(rows),4):
                batch=rows[i:i+4]
                f.prefetch(z,[r['info'] for r in batch])
                for r in batch:
                    b=z.read(r['info'])
                    im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
                    assert im is not None and im.shape[:2]==(r['height'],r['width'])
                    X,mm=prepare([im],SIZE);pp={}
                    with torch.inference_mode():
                        for m in METHODS:
                            t=time.monotonic()
                            if m=='flip':
                                q=person_tensor(raw(X.flip(-1))[0],False)
                                pp[m]=unpack_flip(q,mm,SIZE)[0]
                            else:
                                q=person_tensor(models[m](X)[0],m=='pose')
                                pp[m]=unpack(q,mm,SIZE)[0]
                            out['timing'][m]=out['timing'].get(m,0.)+time.monotonic()-t
                    add_stats(out['groups'].setdefault(r['group'],{}),score_frame(r['gt'],pp,mm[0]))
                    out['done'].append(r['id']);out['image_sha'].append(hashlib.sha256(b).hexdigest())
                    out['range_bytes']=f.received;atomic(a.output,out)
                f.blocks.clear()
                print('POSE_DIAGNOSTIC_PROGRESS',a.index,len(out['done']),len(rows),flush=True)
    finally:f.session.close()
    assert all(torch.equal(v,before[k][n]) for k,model in models.items() for n,v in model.state_dict().items())
    replay_check(out,old)
    out.update(status='COMPLETE',frozen_verified=True,raw_replay_exact=True)
    atomic(a.output,out)
    print('POSE_DIAGNOSTIC_COMPLETE',a.index,len(out['done']),flush=True)

def eligibility(groups,totals):
    # Predetermined development-only capacity gate, not evidence of accuracy.
    p=totals['pairs']['0.01']['0.5']['pose'];f=totals['pairs']['0.01']['0.5']['flip']
    a=p['all'];n=math.ceil(.1*(a['gt']-a['raw']))
    checks=dict(gain_at_least_ten_percent_of_missing=a['union_gain']>=max(1,n),
        exceeds_extra_flip_view=a['union_gain']>f['all']['union_gain'],
        unique_small896_at_least_three=p['small896']['unique_other']>=3,
        gain_at_least_two_groups=sum(v['pairs']['0.01']['0.5']['pose']['all']['union_gain']>0 for v in groups.values())>=2)
    return dict(eligible=all(checks.values()),checks=checks,minimum_gain=max(1,n),
        scope='Permits development of one actual combination only; oracle cannot establish operational gain.')

def summarize(a):
    p=json.loads(a.plan.read_text());assert digest(p)==PLAN_SHA
    receipt=json.loads(a.receipt.read_text());groups={};allids=[];image_sha=[];timing=Counter()
    rs={}
    for path in a.shards.glob('**/pose.json'):
        r=json.loads(path.read_text());i=r['shard']
        assert i not in rs and r['status']=='COMPLETE' and r['frozen_verified'] and r['raw_replay_exact']
        assert r['plan_sha']==PLAN_SHA and r['weight_receipt']==receipt and r['grid']==list(GRID)
        assert r['ids']==r['done']==p['shards'][i]['ids']
        assert len(r['image_sha'])==len(r['ids'])
        assert len(set(r['ids']))==len(r['ids'])
        rs[i]=r
    assert set(rs)==set(range(len(p['shards'])))
    for i,r in sorted(rs.items()):
        allids.extend(r['ids']);image_sha.extend(r['image_sha']);timing.update(r['timing'])
        for g,v in r['groups'].items():add_stats(groups.setdefault(g,{}),v)
    totals={}
    for g,v in groups.items():add_stats(totals,v)
    assert len(set(allids))==len(allids)==totals['frames']==p['frames']==144
    assert totals['gt']==p['gt']==236
    assert totals['curves']['raw'][GRID.index(.4)]==[116,10]
    for v in [totals,*groups.values()]:
        for m,c in v['curves'].items():
            assert len(c)==len(GRID)
            for tp,fp in c:assert 0<=tp<=v['gt'] and fp>=0
        for t,q in v['pairs'].items():
            for it,ms in q.items():
                for m,ss in ms.items():
                    for s,k in ss.items():
                        assert k['raw']<=k['union']<=k['gt'] and k['other']<=k['union']
                        assert k['union_gain']==k['union']-k['raw']
                        assert k['unique_other']+k['unique_raw']+k['both']+k['neither']==k['gt']
    gate=eligibility(groups,totals)
    out=dict(status='COMPLETE',plan_sha=PLAN_SHA,receipt=receipt,groups=groups,totals=totals,timing=timing,
        source_image_sha=digest(image_sha),shards=[digest(rs[i]) for i in sorted(rs)],gate=gate,
        scope='Frozen proposals on previously observed development cohort; retrospective capacity, not validated fusion or a new independent final result.')
    atomic(a.output,out)
    print('POSE_DIAGNOSTIC_SUMMARY',json.dumps(dict(fixed40={m:totals['fixed'][m]['0.4'] for m in METHODS},pairs=totals['pairs']['0.01']['0.5'],gate=gate)),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('weights','score','summary'),required=True)
    for k in ('raw','pose','receipt','plan','previous','output','shards'):p.add_argument('--'+k,type=Path)
    p.add_argument('--index',type=int);a=p.parse_args()
    if a.mode=='weights':
        q=get_weights(a.raw,a.pose);atomic(a.output,q);print('POSE_WEIGHT_RECEIPT',json.dumps(q),flush=True)
    elif a.mode=='score':score(a)
    else:summarize(a)
if __name__=='__main__':main()
