"""Same frozen high-resolution raw detector and locked MRSI/MOT clips.
Actual current-frame crop inference, no GT before decisions, aggregate outputs.
"""
import argparse,json,hashlib,time,zipfile
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from object_gap_recheck import plan,recheck,accept,BASES,GRID,METHODS
from temporal_features_fuzzy import GRID as RAW_GRID,SIZE
from run_temporal_fuzzy import metric,mot_record_generator
from temporal_fuzzy_plan import open_source,build,TUNE,EVAL
from run_mrsi import read_label
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from support_shards import atomic,digest
from visual import iou
from dual_infer import prepare,unpack
from detail_detector import extract

class Detector:
    def __init__(self,model):self.model=model
    @torch.inference_mode()
    def infer(self,im,size):
        X,meta=prepare([im],size)
        if size==SIZE:
            f=extract(self.model,X)[1:];p=self.model.model[-1](list(f))[0]
        else:p=self.model(X)[0]
        return unpack(p,meta,size)[0],meta[0]

def evaluate_clip(det,records,ref,has_ids):
    raw_curve=[Counter() for _ in RAW_GRID]
    curves={m:{str(b):[Counter() for _ in GRID] for b in BASES} for m in METHODS}
    diag=Counter();timing=Counter();ids=[]
    def load(r):
        key,im,gt,ident=r
        t=time.monotonic();raw,meta=det.infer(im,SIZE);timing['full']+=time.monotonic()-t
        ids.append(ident);return dict(key=key,im=im,gt=gt,raw=raw,meta=meta)
    def score(l,c,r):
        im=c['im'];raw=c['raw'];meta=c['meta'];gt=c['gt']
        q=[];local=[]
        if l is not None and r is not None and l['key']+1==c['key']==r['key']-1 and l['im'].shape==im.shape==r['im'].shape:
            t=time.monotonic()
            q,d=plan(l['im'],im,r['im'],l['raw'],raw,r['raw']);timing['query_plan']+=time.monotonic()-t
            diag.update(d);diag['interior_frames']+=1
            t=time.monotonic()
            local,d=recheck(im,q,lambda crop,size:det.infer(crop,size)[0])
            timing['crop']+=time.monotonic()-t;d.pop('queries');diag.update(d)
        # GT evaluation only after planning and re-detection.
        raw40,hit=metric(gt,raw[raw[:,4]>=.4],meta,has_ids)
        if has_ids and l is not None and r is not None and l['key']+1==c['key']==r['key']-1:
            _,a=metric(l['gt'],l['raw'][l['raw'][:,4]>=.4],l['meta'],True)
            _,b=metric(r['gt'],r['raw'][r['raw'][:,4]>=.4],r['meta'],True)
            gaps={k for k in a.keys()&b.keys()&hit.keys() if a[k] and b[k] and not hit[k]}
            diag['actual_bracketed_misses']+=len(gaps)
            valid=gt[(gt[:,6]>0)&(gt[:,7]==1)]
            seeds=np.asarray([v['seed'] for v in q]).reshape(-1,4)
            boxes=np.asarray([v['box'] for v in local]).reshape(-1,5)
            sg=iou(valid[:,2:6],seeds)>=.5;cg=iou(valid[:,2:6],boxes[:,:4])>=.5
            diag['bracketed_misses_queried']+=sum(int(int(k) in gaps and v) for k,v in zip(valid[:,1],sg.any(1)))
            diag['bracketed_misses_crop_covered']+=sum(int(int(k) in gaps and v) for k,v in zip(valid[:,1],cg.any(1)))
        # Low-floor union matching is an oracle upper bound (not output).
        boxes=np.asarray([v['box'] for v in local]).reshape(-1,5)
        low,_=metric(gt,raw,meta,False)
        union,_=metric(gt,np.vstack((raw,boxes)),meta,False)
        diag.update(low_raw_tp=low['tp'],low_union_tp=union['tp'],oracle_gain=union['tp']-low['tp'])
        t=time.monotonic()
        for j,h in enumerate(RAW_GRID):
            v,_=metric(gt,raw[raw[:,4]>=h],meta,False);raw_curve[j].update(v)
        for m in METHODS:
            for b in BASES:
                for j,h in enumerate(GRID):
                    v,_=metric(gt,accept(raw,local,b,m,h),meta,False);curves[m][str(b)][j].update(v)
        timing['metrics']+=time.monotonic()-t
    l=None;c=None
    for v in records:
        r=load(v)
        if c is not None:score(l,c,r)
        l,c=c,r
    if c is not None:score(l,c,None)
    assert ids==ref['identity']
    for q,o in zip(raw_curve,ref['curves']['raw']):
        assert dict(q)=={k:o[k] for k in q},('baseline changed',q,o)
    return dict(clip=ref['clip'],frames=len(ids),identity_sha=digest(ids),raw_curve=raw_curve,curves=curves,
        diagnostics=diag,timing=timing,raw_replay_exact=True)

def rail_records(a,ref,det,done):
    p=json.loads(a.plan.read_text());file,f=open_source(a.group,3500)
    try:
        with zipfile.ZipFile(f) as z:
            p0,clips,info=build(z,file['checksum']);assert p0==p
            for c,rr in zip(clips[a.group],ref['clips']):
                def records():
                    for k in range(0,len(c['rows']),2):
                        v=c['rows'][k:k+2];f.prefetch(z,[info[x] for _,pa,i in v for x in (pa,i)])
                        for index,pa,i in v:
                            b=z.read(i);ann=z.read(pa);gt,_,size=read_label(ann)
                            im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
                            assert im is not None and (im.shape[1],im.shape[0])==size
                            yield index,im,gt,dict(id=digest([pa,i]),image_sha=hashlib.sha256(b).hexdigest(),
                                label_sha=hashlib.sha256(ann).hexdigest(),index=index)
                        f.blocks.clear()
                done(evaluate_clip(det,records(),rr,False))
    finally:f.session.close()

def mot_records(a,ref,det,done):
    from trackers import download_dataset
    from run_visual import mot_frames
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(a.root))
    root=a.root/'mot17'/'val';files=mot_frames(root,a.group)
    g=np.loadtxt(root/f'MOT17-{a.group}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
    for c in ref['clips']:
        ks=[v['index'] for v in c['identity']]
        done(evaluate_clip(det,mot_record_generator(files,g,ks),c,True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=('mrsi','mot17'),required=True)
    p.add_argument('--group',required=True)
    for k in ('reference','plan','weights','root','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    assert a.group in (TUNE+EVAL if a.dataset=='mrsi' else ('02','09'))
    ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['frozen_verified'] and ref['dataset']==a.dataset and ref['group']==a.group
    assert ref['grid']==list(RAW_GRID) and ref['weights_sha']==sha(a.weights)==LARGE_SHA
    if a.dataset=='mrsi':assert ref['plan_sha']==digest(json.loads(a.plan.read_text()))
    m=YOLO(str(a.weights)).model.float().eval()
    for par in m.parameters():par.requires_grad_(False)
    before={n:v.detach().clone() for n,v in m.state_dict().items()};det=Detector(m)
    out=dict(status='INCOMPLETE',dataset=a.dataset,group=a.group,role=ref['role'],
        weights_sha=LARGE_SHA,reference_sha=digest(ref),raw_grid=RAW_GRID,grid=GRID,bases=BASES,clips=[],
        scope='Previously inspected development clips, offline one-frame lookahead; no independent final validation.')
    def done(c):
        out['clips'].append(c);atomic(a.output,out)
        print('OBJECT_GAP_CLIP',a.dataset,a.group,c['frames'],json.dumps(c['diagnostics']),flush=True)
    {'mrsi':rail_records,'mot17':mot_records}[a.dataset](a,ref,det,done)
    assert len(out['clips'])==len(ref['clips']) and all(torch.equal(v,before[n]) for n,v in m.state_dict().items())
    out.update(status='COMPLETE',frozen_verified=True,raw_replay_exact=True);atomic(a.output,out)
    print('OBJECT_GAP_COMPLETE',a.dataset,a.group,sum(c['frames'] for c in out['clips']),flush=True)
if __name__=='__main__':main()
