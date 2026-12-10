"""Real frame rechecks, locked Freight/MOT replay and Metro label/image audit."""
import argparse,hashlib,json,time,zipfile
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from run_object_gap_recheck import Detector
from adaptive_object_tnorm import projections,pool,recheck,output,add_adaptive_local_scores,BASES,GRID,METHODS,RADIUS
from temporal_features_fuzzy import GRID as RAW_GRID,SIZE
from run_temporal_fuzzy import metric,mot_record_generator
from temporal_fuzzy_plan import open_source,build,TUNE,EVAL
from run_mrsi import read_label
from run_bounded_mrsi import parse_metro
from recover_metro_dimensions import embedded_image
from run_uav_verified import provenance
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from support_shards import atomic,digest
from visual import iou

METRO_TUNE=('20201112','20201113','20201120','20201224')
METRO_EVAL=('20210115','20210226','20210305','20210313')
MOT=('02','09')
METRO_PLAN_SHA='920f259e2decb1c1fbebba0a33c59e7be6be1908211e4fd13e5175e298a8b26d'

def matched(gt,p):
    g=gt[(gt[:,6]>0)&(gt[:,7]==1)]
    sim=iou(g[:,2:6],p[:,:4]);ok=sim>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    hit=np.zeros(len(g),bool);hit[i[ok[i,j]]]=True
    return g,hit

def coverage(g,b):
    return (iou(g[:,2:6],np.asarray(b).reshape(-1,4))>=.5).any(1)

def new_curves():
    return {m:{str(b):[Counter() for _ in GRID] for b in BASES} for m in METHODS}

def score_clip(det,records,name,has_ids,ref=None):
    records=list(records);assert records
    raw_curve=[Counter() for _ in RAW_GRID];curves=new_curves()
    diag=Counter();timing=Counter();identities=[];segments=[];s=[]
    for key,im,gt,ident in records:
        if s and (key!=s[-1]['key']+1 or im.shape!=s[-1]['im'].shape):
            segments.append(s);s=[]
        z=time.monotonic();raw,meta=det.infer(im,SIZE);timing['full']+=time.monotonic()-z
        s.append(dict(key=key,im=im,gt=gt,raw=raw,meta=meta));identities.append(ident)
    if s:segments.append(s)
    for rr in segments:
        ims=[r['im'] for r in rr];raws=[r['raw'] for r in rr]
        z=time.monotonic();pp=projections(ims,raws);timing['flow']+=time.monotonic()-z
        data=[]
        # All inference, proposal, crop and adaptive membership decisions are
        # completed before reference labels are consulted for scoring.
        for t,r in enumerate(rr):
            im,raw,meta=r['im'],r['raw'],r['meta'];h,w=im.shape[:2]
            z=time.monotonic();rows,d=pool(raw,pp[t],t,w,h);diag.update(d)
            timing['planning']+=time.monotonic()-z
            z=time.monotonic();schedules,local,d=recheck(im,rows,lambda a,b:det.infer(a,b)[0])
            timing['crop']+=time.monotonic()-z;diag.update(d)
            diag['frames_with_query']+=int(bool(schedules['product']))
            data.append(dict(**r,rows=rows,schedules=schedules,local=local))
        z=time.monotonic();add_adaptive_local_scores(data);timing['adaptive_normalization']+=time.monotonic()-z
        # GT is now used only for evaluation and post-hoc missed-object diagnostics.
        hits=[metric(r['gt'],r['raw'][r['raw'][:,4]>=.4],r['meta'],has_ids)[1] for r in data]
        for t,r in enumerate(data):
            gt,raw,meta=r['gt'],r['raw'],r['meta']
            g,hit=matched(gt,raw[raw[:,4]>=.4]);missing=~hit
            seed=coverage(g,[q['seed'] for q in r['schedules']['product']])
            loc=coverage(g,[q['box'][:4] for q in r['local']['product']])
            diag.update(raw_missing=int(missing.sum()),missing_query_covered=int((missing&seed).sum()),
                missing_crop_covered=int((missing&loc).sum()))
            if has_ids:
                keys=range(max(0,t-RADIUS),min(len(data),t+RADIUS+1))
                support=np.array([sum(int(hits[k].get(int(i),False)) for k in keys if k!=t) for i in g[:,1]])
                eligible=missing&(support>=2)
                diag.update(misses_two_detected_neighbors=int(eligible.sum()),
                    eligible_query_covered=int((eligible&seed).sum()),eligible_crop_covered=int((eligible&loc).sum()))
            boxes=np.asarray([q['box'] for q in r['local']['product']]).reshape(-1,5)
            low,_=metric(gt,raw,meta,False)
            union,_=metric(gt,np.vstack((raw,boxes)),meta,False)
            diag.update(low_raw_tp=low['tp'],low_union_tp=union['tp'],oracle_gain=union['tp']-low['tp'])
            z=time.monotonic()
            for j,a in enumerate(RAW_GRID):
                q,_=metric(gt,raw[raw[:,4]>=a],meta,False);raw_curve[j].update(q)
            for m in METHODS:
                schedule_name='mean' if m in ('mean_full','mean_crop_only','adaptive_min_mean','adaptive_product_mean') else 'product'
                v=r['local'][schedule_name]
                for base in BASES:
                    for j,threshold in enumerate(GRID):
                        q,_=metric(gt,output(raw,r['local'],base,m,threshold),meta,False);curves[m][str(base)][j].update(q)
            timing['metrics']+=time.monotonic()-z
    if ref is not None:
        assert identities==ref['identity']
        for q,o in zip(raw_curve,ref['curves']['raw']):
            assert dict(q)=={k:o[k] for k in q},('raw replay differs',q,o)
    assert len(identities)==len({i['id'] for i in identities})
    return dict(clip=name,frames=len(identities),identity=identities,identity_sha=digest(identities),
        segments=[len(x) for x in segments],raw_curve=raw_curve,curves=curves,
        diagnostics=diag,timing=timing,raw_replay_exact=ref is not None)

def freight(a,det,out):
    old=json.loads(a.reference.read_text());p=json.loads(a.plan.read_text())
    assert old['status']=='COMPLETE' and old['frozen_verified'] and old['dataset']=='mrsi' and old['group']==a.group
    assert old['weights_sha']==LARGE_SHA and old['plan_sha']==digest(p)
    out.update(reference_sha=digest(old),plan_sha=digest(p),role=old['role'])
    file,f=open_source(a.group,3500)
    try:
        with zipfile.ZipFile(f) as z:
            p0,clips,info=build(z,file['checksum']);assert p0==p
            for c,ref in zip(clips[a.group],old['clips']):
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
                save(a,out,score_clip(det,records(),ref['clip'],False,ref))
            assert len(out['clips'])==len(old['clips'])
        out['range_bytes']=f.received
    finally:f.session.close()

def mot(a,det,out):
    old=json.loads(a.reference.read_text())
    assert old['status']=='COMPLETE' and old['frozen_verified'] and old['dataset']=='mot17' and old['group']==a.group
    assert old['weights_sha']==LARGE_SHA
    out.update(reference_sha=digest(old),role='challenge')
    from trackers import download_dataset
    from run_visual import mot_frames
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(a.root))
    root=a.root/'mot17'/'val';files=mot_frames(root,a.group)
    g=np.loadtxt(root/f'MOT17-{a.group}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
    for c in old['clips']:
        keys=[v['index'] for v in c['identity']]
        save(a,out,score_clip(det,mot_record_generator(files,g,keys),c['clip'],True,c))

def metro(a,det,out):
    from audit_rail_window_feasibility import metro as open_metro,plan,label_stats
    p=json.loads(a.plan.read_text());label_ref=json.loads(a.reference.read_text())
    assert digest(p)==METRO_PLAN_SHA==label_ref['plan_sha']
    assert label_ref['status']=='COMPLETE_SAMPLE' and label_ref['group']==a.group
    out.update(plan_sha=METRO_PLAN_SHA,reference_sha=digest(label_ref),
        role='tune' if a.group in METRO_TUNE else 'challenge',selected=label_ref['selected'],excluded={},checked=[])
    f=open_metro()
    try:
        with zipfile.ZipFile(f) as z:
            p0,windows,info=plan(z);assert p==p0
            assert len(windows[a.group])==len(label_ref['windows'])
            for j,(rows,old) in enumerate(zip(windows[a.group],label_ref['windows'])):
                assert [v['id'] for v in rows]==[v['id'] for v in old['rows']]
                rec=[]
                for k in range(0,len(rows),2):
                    batch=rows[k:k+2];f.prefetch(z,[info[v[x]] for v in batch for x in ('label','image')])
                    for r,o in zip(batch,old['rows'][k:k+2]):
                        ann=z.read(r['label']);b=z.read(r['image'])
                        assert r['index']==o['index'] and hashlib.sha256(ann).hexdigest()==o['label_sha']
                        dims,c=label_stats(ann);assert dims==o['size'] and dict(c)==o['counts']
                        gt,_,size,_=parse_metro(ann)
                        im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
                        # LabelMe embedded image is the annotated source. Require
                        # correspondence to paired archive PNG even when same size.
                        e=embedded_image(json.loads(ann))
                        reason=None
                        if im is None or e is None:reason='decode_or_embedded_missing'
                        elif (e.shape[1],e.shape[0])!=size:reason='embedded_dimensions'
                        else:
                            v=provenance(e,im)
                            if not v['pass_check']:reason='provenance_failed'
                        ident=dict(id=r['id'],index=r['index'],label_sha=o['label_sha'],
                            image_sha=hashlib.sha256(b).hexdigest())
                        out['checked'].append(ident)
                        if reason:
                            out['excluded'][r['id']]=reason;continue
                        ident=dict(**ident,embedded_sha=hashlib.sha256(e.tobytes()).hexdigest())
                        rec.append((r['index'],e,gt,ident))
                    f.blocks.clear()
                if rec:save(a,out,score_clip(det,rec,digest([a.group,j]),False))
                else:atomic(a.output,out)
            ids=[v['id'] for v in out['checked']]
            scored=[v['id'] for c in out['clips'] for v in c['identity']]
            assert ids==[v['id'] for w in label_ref['windows'] for v in w['rows']]
            assert len(ids)==len(set(ids))==out['selected']
            assert set(scored).isdisjoint(out['excluded']) and set(scored)|set(out['excluded'])==set(ids)
            out['range_bytes']=f.received
    finally:f.session.close()

def save(a,out,c):
    out['clips'].append(c);atomic(a.output,out)
    print('WINDOW_CLIP',a.dataset,a.group,c['frames'],json.dumps(c['diagnostics']),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('freight','metro','mot17'),required=True)
    p.add_argument('--group',required=True)
    for k in ('reference','plan','weights','root','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    assert a.group in {'freight':TUNE+EVAL,'metro':METRO_TUNE+METRO_EVAL,'mot17':MOT}[a.dataset]
    assert sha(a.weights)==LARGE_SHA
    m=YOLO(str(a.weights)).model.float().eval()
    for par in m.parameters():par.requires_grad_(False)
    before={n:v.detach().clone() for n,v in m.state_dict().items()};det=Detector(m)
    out=dict(status='INCOMPLETE',dataset=a.dataset,group=a.group,weights_sha=LARGE_SHA,
        raw_grid=RAW_GRID,grid=GRID,bases=BASES,clips=[],
        scope='Previously inspected development clips, numeric-index windows, offline lookahead up to three frames.')
    {'freight':freight,'metro':metro,'mot17':mot}[a.dataset](a,det,out)
    assert all(torch.equal(v,before[n]) for n,v in m.state_dict().items())
    out.update(status='COMPLETE',frozen_verified=True);atomic(a.output,out)
    print('WINDOW_COMPLETE',a.dataset,a.group,sum(c['frames'] for c in out['clips']),len(out.get('excluded',{})),flush=True)
if __name__=='__main__':main()
