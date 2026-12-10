"""Frozen ByteTrack + appearance-guided multiscale crop recovery."""
import argparse,time,hashlib
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
import run_scene_graph_tnorm as source
from tracklet_appearance_tnorm import track_full_scored,gap_proposals
from tracklet_appearance_v2 import METHODS,BASES,GRID,MAX_CROPS,schedule_shared,recheck_shared,output
from temporal_features_fuzzy import GRID as RAW_GRID,SIZE
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from support_shards import atomic,digest

def score_clip(det,records,name,has_ids,ref=None):
    records=list(records);assert records
    raw_curve=[Counter() for _ in RAW_GRID]
    curves={m:{str(b):[Counter() for _ in GRID] for b in BASES} for m in METHODS}
    identities=[];diag=Counter();timing=Counter();segments=[];segment=[];last=None
    for key,im,gt,ident in records:
        if segment and (key!=last+1 or im.shape!=segment[-1]['im'].shape):
            segments.append(segment);segment=[]
        z=time.monotonic();raw,meta=det.infer(im,SIZE);timing['full']+=time.monotonic()-z
        segment.append(dict(key=key,im=im,gt=gt,ident=ident,raw=raw,meta=meta));identities.append(ident);last=key
    if segment:segments.append(segment)
    for seq in segments:
        ims=[r['im'] for r in seq];raws=[r['raw'] for r in seq]
        z=time.monotonic();tracks=track_full_scored(ims,raws);proposals=gap_proposals(ims,raws,tracks)
        timing['association']+=time.monotonic()-z
        diag['track_observations']+=len(tracks)
        diag['unique_track_ids']+=len({r['track'] for r in tracks})
        diag['tracklet_gaps']+=sum(len(v) for v in proposals)
        locals=[];schedules=[]
        for t,(r,rows) in enumerate(zip(seq,proposals)):
            chosen=schedule_shared(rows);schedules.append(chosen)
            z=time.monotonic();local,d=recheck_shared(r['im'],chosen,lambda crop,size:det.infer(crop,size)[0])
            timing['crop']+=time.monotonic()-z;diag.update(d);locals.append(local)
        for t,(r,chosen,local) in enumerate(zip(seq,schedules,locals)):
            gt,raw,meta=r['gt'],r['raw'],r['meta']
            base=raw[raw[:,4]>=.4];g,hit=source.matched(gt,base);miss=~hit
            diag['raw_missing']+=int(miss.sum())
            seeds=np.asarray([q['seed'] for q in chosen],float).reshape(-1,4)
            boxes=np.asarray([q['box'] for q in local],float).reshape(-1,5)
            seedcov=source.coverage(g,seeds)
            loccov=source.coverage(g,boxes[:,:4] if len(boxes) else [])
            diag.update(query_seed_covered=int((miss&seedcov).sum()),
                local_box_covered=int((miss&loccov).sum()),
                local_candidate_count=len(local))
            low,_=source.metric(gt,raw,meta,False)
            union,_=source.metric(gt,np.vstack((base,boxes)),meta,False)
            lowunion,_=source.metric(gt,np.vstack((raw,boxes)),meta,False)
            diag.update(base_oracle_gain=union['tp']-int(hit.sum()),
                low_oracle_gain=lowunion['tp']-low['tp'])
            z=time.monotonic()
            for j,h in enumerate(RAW_GRID):
                raw_curve[j].update(source.metric(gt,raw[raw[:,4]>=h],meta,False)[0])
            for m in METHODS:
                for b in BASES:
                    for j,h in enumerate(GRID):
                        curves[m][str(b)][j].update(source.metric(gt,output(raw,local,b,m,h),meta,False)[0])
            timing['metrics']+=time.monotonic()-z
    if ref is not None:
        assert identities==ref['identity']
        for q,o in zip(raw_curve,ref['curves']['raw']):
            assert dict(q)=={k:o[k] for k in q},('raw replay differs',q,o)
    assert len(identities)==len({i['id'] for i in identities})
    return dict(clip=name,frames=len(identities),identity=identities,identity_sha=digest(identities),
        segments=[len(x) for x in segments],raw_curve=raw_curve,curves=curves,
        diagnostics=diag,timing=timing,raw_replay_exact=ref is not None)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('freight','metro','mot17'),required=True)
    p.add_argument('--group',required=True)
    for k in ('reference','plan','weights','root','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    assert sha(a.weights)==LARGE_SHA
    model=YOLO(str(a.weights)).model.float().eval()
    for par in model.parameters():par.requires_grad_(False)
    before={n:v.detach().clone() for n,v in model.state_dict().items()};det=source.Detector(model)
    out=dict(status='INCOMPLETE',dataset=a.dataset,group=a.group,weights_sha=LARGE_SHA,
        raw_grid=RAW_GRID,grid=GRID,bases=BASES,clips=[],
        scope='Previously inspected development clips; ByteTrack persistent IDs, endpoint HSV appearance and two-scale 640 crop confirmation; offline.')
    old=source.score_clip;source.score_clip=score_clip
    try:{'freight':source.freight,'metro':source.metro,'mot17':source.mot}[a.dataset](a,det,out)
    finally:source.score_clip=old
    assert all(torch.equal(v,before[n]) for n,v in model.state_dict().items())
    out.update(status='COMPLETE',frozen_verified=True);atomic(a.output,out)
    print('TRACKLET_APPEARANCE_COMPLETE',a.dataset,a.group,sum(c['frames'] for c in out['clips']),flush=True)

if __name__=='__main__':main()
