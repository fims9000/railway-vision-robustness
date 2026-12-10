"""Re-score the trained heads with isolated class/quality/regression components."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
import run_scene_graph_tnorm as source
from temporal_refinement import context_plan,pack,nms as native_nms
from temporal_refinement_native import Native
from temporal_refinement_ablation import HEADS,VARIANTS,ablation_boxes,score_values
from run_temporal_refinement import read_heads
from temporal_features_fuzzy import GRID
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from support_shards import atomic,digest

def score_clip(native,heads,records,name,has_ids,ref=None):
    rows=[];segments=[];last=None
    for key,im,gt,identity in records:
        if rows and (key!=last+1 or im.shape[:2]!=(rows[-1]['meta'][5],rows[-1]['meta'][4])):
            segments.append(rows);rows=[]
        rows.append(native.infer(im,key,identity,gt));last=key
    if rows:segments.append(rows)
    curves={m:[Counter() for _ in GRID] for m in ['bank',*[f'{h}_{v}' for h in HEADS for v in VARIANTS]]}
    raw=[Counter() for _ in source.RAW_GRID];diagnostics=Counter();stats=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for seg in segments:
        for t,row in enumerate(seg):
            gt,meta,raw0,bank=row['gt'],row['meta'],row['raw'],row['boxes']
            diagnostics.update(frames=1,gt=len(gt),native_boxes=len(raw0),bank_boxes=len(bank))
            for j,th in enumerate(source.RAW_GRID):
                q,_=source.metric(gt,raw0[raw0[:,4]>=th],meta,False);raw[j].update(q)
            bank_out=native_nms(bank)
            for j,th in enumerate(GRID):
                q,_=source.metric(gt,bank_out[bank_out[:,4]>=th],meta,False);curves['bank'][j].update(q)
            for key,head in heads.items():
                plan=context_plan(seg,t,head.mode=='spatial')
                p=pack(seg,t,np.arange(len(bank)),plan)
                with torch.no_grad():o=head(p)
                vals=score_values(row,o)
                for label,metrics in vals.items():
                    if label=='label_counts':
                        stats[key][label]['counts'].append(metrics);continue
                    for metric,v in metrics.items():stats[key][label][metric].extend(v)
                for variant in VARIANTS:
                    pred=ablation_boxes(row,o,variant);name2=f'{key}_{variant}'
                    for j,th in enumerate(GRID):
                        q,_=source.metric(gt,pred[pred[:,4]>=th],meta,False);curves[name2][j].update(q)
    ids=[v['identity'] for seg in segments for v in seg]
    if ref is not None:
        assert ids==ref['identity']
        for q,o in zip(raw,ref['curves']['raw']):assert dict(q)=={k:o[k] for k in q}
    serial={}
    for key,labels in stats.items():
        serial[key]={}
        for label,metrics in labels.items():
            serial[key][label]={}
            for metric,arr in metrics.items():
                if metric=='counts':
                    c=Counter()
                    for x in arr:c.update(x)
                    serial[key][label][metric]=dict(c)
                else:
                    x=np.asarray(arr,float)
                    serial[key][label][metric]=np.quantile(x,[0,.1,.5,.9,.99,1]).round(6).tolist() if len(x) else []
    return dict(clip=name,frames=len(ids),identity=ids,identity_sha=digest(ids),
        segments=[len(x) for x in segments],curves=dict(raw=raw,**curves),
        diagnostics=dict(diagnostics),score_stats=serial,raw_replay_exact=ref is not None)

def main():
    a=argparse.ArgumentParser();a.add_argument('--dataset',choices=('freight',),default='freight');a.add_argument('--group',required=True)
    for k in ('reference','plan','weights','bundle','receipt','root','output'):a.add_argument('--'+k,type=Path,required=True)
    x=a.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2);assert sha(x.weights)==LARGE_SHA
    model=YOLO(str(x.weights)).model.float().eval();native=Native(model)
    receipt=__import__('json').loads(x.receipt.read_text())
    assert receipt['status']=='COMPLETE' and receipt['frozen_verified'] and sha(x.bundle)==receipt['bundle_sha']
    heads,b=read_heads(x.bundle);heads={k:v for k,v in heads.items() if k in HEADS};assert set(heads)==set(HEADS)
    out=dict(status='INCOMPLETE',dataset='freight',group=x.group,weights_sha=LARGE_SHA,
        bundle_sha=sha(x.bundle),fit_manifest_sha=receipt['fit_manifest_sha'],
        raw_grid=source.RAW_GRID,grid=GRID,heads=list(HEADS),variants=list(VARIANTS),clips=[])
    old=source.score_clip;source.score_clip=lambda det,records,name,has_ids,ref=None:score_clip(native,heads,records,name,has_ids,ref)
    try:source.freight(x,native,out)
    finally:source.score_clip=old
    native.verify_frozen();out.update(status='COMPLETE',frozen_verified=True);atomic(x.output,out)
    print('REFINEMENT_ABLATION_COMPLETE',x.group,sum(c['frames'] for c in out['clips']),flush=True)
if __name__=='__main__':main()
