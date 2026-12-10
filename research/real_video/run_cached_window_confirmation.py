"""New paired-snapshot diagnostic. The old strict historical-replay trial is NOT repaired or overwritten.
Use the same model, frames, proposals, four-query schedules and exact score rules.
Only predictions and source hashes are exported, never source images or GT rows.
"""
import argparse,json,platform,time
from pathlib import Path
from collections import Counter
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_object_window_confirmation import get_mot17,Detector
from run_temporal_fuzzy import metric,mot_record_generator
from temporal_features_fuzzy import GRID as RAW_GRID,SIZE
from object_window_recheck import projections,pool,GRID as OLD_GRID,output as legacy_output
from object_window_confirmation import BASES,OLD,METHODS,MEAN_SCHEDULE,recheck,output,blank,add_prefix,at,score_rules
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from support_shards import atomic,digest

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    return x

def verify_local(schedules,local):
    for name in ('product','mean'):
        seeds={tuple(r['seed']):r for r in schedules[name]}
        assert len(seeds)==len(schedules[name])<=4
        assert len(local[name])<=len(seeds)
        for r in local[name]:
            q=seeds[tuple(r['seed'])];a,b=q['e'];l=float(r['box'][4])
            expected=dict(crop_only=l,mean_shared=(a+b+l)/3,minimum=min(a,b,l),
                product=a*b*l,mean_full=(a+b+l)/3,**score_rules(a,b,l))
            assert r['scores']==expected
            assert np.isfinite(r['box']).all() and len(r['box'])==5

def capture(det,records,ref):
    rows=[];identity=[];truth=[];timing=Counter()
    for k,im,gt,i in records:
        z=time.monotonic();raw,meta=det.infer(im,SIZE);timing['full']+=time.monotonic()-z
        rows.append((k,im,raw,meta));identity.append(i);truth.append(gt)
    assert identity==ref['identity']
    assert all(b[0]==a[0]+1 for a,b in zip(rows,rows[1:]))
    assert len({r[1].shape for r in rows})==1
    z=time.monotonic();pp=projections([r[1] for r in rows],[r[2] for r in rows]);timing['flow']+=time.monotonic()-z
    frames=[];diag=Counter()
    for t,(key,im,raw,meta) in enumerate(rows):
        h,w=im.shape[:2];z=time.monotonic();q,d=pool(raw,pp[t],t,w,h);diag.update(d)
        timing['planning']+=time.monotonic()-z;z=time.monotonic()
        schedules,local,d=recheck(im,q,lambda a,b:det.infer(a,b)[0])
        timing['crop']+=time.monotonic()-z;diag.update(d)
        row=plain(dict(identity=identity[t],raw=raw,meta=meta,schedules=schedules,local=local))
        verify_local(row['schedules'],row['local'])
        frames.append(row)
    return dict(clip=ref['clip'],frames=frames,diagnostics=dict(diag),timing=dict(timing)),truth

def evaluate(cache,truth,ref,old):
    assert [r['identity'] for r in cache['frames']]==ref['identity']==old['identity']
    assert len(cache['frames'])==len(truth)
    tabs={'raw':blank(),**{f'{m}:{b}':blank() for m in METHODS for b in BASES}}
    direct={m:{str(b):[Counter() for _ in OLD_GRID] for b in BASES} for m in METHODS}
    rawdirect=[Counter() for _ in RAW_GRID]
    for row,gt in zip(cache['frames'],truth):
        raw=np.asarray(row['raw'],float).reshape(-1,5)
        verify_local(row['schedules'],row['local'])
        local={s:[dict(r,box=np.asarray(r['box'],float),seed=np.asarray(r['seed'],float)) for r in v] for s,v in row['local'].items()}
        measure=lambda p:metric(gt,p,row['meta'],False)[0]
        add_prefix(tabs['raw'],np.empty((0,5)),raw,measure)
        for j,t in enumerate(RAW_GRID):rawdirect[j].update(measure(raw[raw[:,4]>=t]))
        for m in METHODS:
            v=local['mean' if m in MEAN_SCHEDULE else 'product']
            for b in BASES:
                original=raw[raw[:,4]>=b];n=len(original);p=output(raw,v,b,m,0)
                assert np.array_equal(p[:n],original)
                add_prefix(tabs[f'{m}:{b}'],original,p[n:],measure)
                for j,t in enumerate(OLD_GRID):
                    q=output(raw,v,b,m,t)
                    if m in OLD:assert np.array_equal(q,legacy_output(raw,v,b,m,t))
                    assert np.array_equal(q,np.vstack((p[:n],p[n:][p[n:,4]>=t])))
                    direct[m][str(b)][j].update(measure(q))
    for t,q,o in zip(RAW_GRID,rawdirect,ref['curves']['raw']):
        a=at(tabs['raw'],t);assert a==dict(q) and a=={k:o[k] for k in a}
    diffs=[]
    for m in METHODS:
        for b in BASES:
            for j,t in enumerate(OLD_GRID):
                current=dict(direct[m][str(b)][j]);assert at(tabs[f'{m}:{b}'],t)==current
                if m in OLD:
                    previous=old['curves'][m][str(b)][j]
                    if previous!=current:diffs.append(dict(method=m,base=b,threshold=t,previous=previous,current=current))
    diag=cache['diagnostics']
    keys=('product_queries','mean_queries','product_returned','mean_returned','same_query_ids','physical_crop_calls','seed_count','supported','valid_pool')
    changes={k:dict(previous=old['diagnostics'][k],current=diag[k]) for k in keys if diag[k]!=old['diagnostics'][k]}
    return dict(clip=cache['clip'],frames=len(truth),tables=tabs,raw_replay_exact=True,
        same_input_prefix_exact=True,previous_curve_differences=diffs,previous_query_changes=changes,
        evidence_sha=digest(cache))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=('02','09'),required=True)
    p.add_argument('--repeat',choices=('a','b'),required=True)
    for k in ('reference','previous','weights','root','output','evidence'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    ref=json.loads(a.reference.read_text());old=json.loads(a.previous.read_text())
    assert ref['status']==old['status']=='COMPLETE' and ref['frozen_verified'] and old['frozen_verified']
    assert (ref['dataset'],ref['group'])==('mot17',a.group)
    assert old['reference_sha']==digest(ref) and old['weights_sha']==ref['weights_sha']==sha(a.weights)==LARGE_SHA
    assert ref['grid']==list(RAW_GRID) and old['grid']==list(OLD_GRID) and old['bases']==list(BASES)
    assert len(ref['clips'])==len(old['clips'])
    model=YOLO(str(a.weights)).model.float().eval()
    for v in model.parameters():v.requires_grad_(False)
    before={n:v.detach().clone() for n,v in model.state_dict().items()};det=Detector(model)
    files,g=get_mot17(a.root,a.group,ref)
    env=dict(opencv=cv2.__version__,numpy=np.__version__,torch=str(torch.__version__),machine=platform.machine(),platform=platform.platform())
    evidence=dict(status='INCOMPLETE',dataset='mot17',group=a.group,repeat=a.repeat,weights_sha=LARGE_SHA,
        reference_sha=digest(ref),previous_sha=digest(old),environment=env,clips=[])
    out=dict(**{k:v for k,v in evidence.items() if k!='clips'},clips=[],methods=list(METHODS),bases=list(BASES))
    for c,o in zip(ref['clips'],old['clips']):
        keys=[i['index'] for i in c['identity']]
        cache,truth=capture(det,mot_record_generator(files,g,keys),c)
        evidence['clips'].append(cache);atomic(a.evidence,evidence)
        replay=json.loads(a.evidence.read_text())['clips'][-1]
        assert replay==cache
        result=evaluate(replay,truth,c,o)
        out['clips'].append(result);atomic(a.output,out)
        print('CACHE_CLIP',a.group,a.repeat,c['clip'],len(truth),len(result['previous_curve_differences']),json.dumps(result['previous_query_changes']),flush=True)
    assert all(torch.equal(v,before[n]) for n,v in model.state_dict().items())
    evidence.update(status='COMPLETE',frozen_verified=True);atomic(a.evidence,evidence)
    out.update(status='COMPLETE',frozen_verified=True,evidence_sha=digest(evidence));atomic(a.output,out)
    print('CACHE_COMPLETE',a.group,a.repeat,out['evidence_sha'],flush=True)
if __name__=='__main__':main()
