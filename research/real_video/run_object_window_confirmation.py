"""Frozen original images/weights and exact-score confirmation ablation."""
import argparse,json,re,time
from pathlib import Path
from collections import Counter
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_object_window_recheck import Detector,matched,coverage
from object_window_recheck import projections,pool,RADIUS,GRID as OLD_GRID,output as legacy_output
from run_temporal_fuzzy import metric,mot_record_generator
from temporal_features_fuzzy import GRID as RAW_GRID,SIZE
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from support_shards import atomic,digest
from object_window_confirmation import BASES,OLD,METHODS,MEAN_SCHEDULE,recheck,output,blank,add_prefix,at

def score_clip(det,records,ref,old=None):
    rows=[];timing=Counter();diag=Counter();ident=[]
    tabs={'raw':blank(),**{f'{m}:{b}':blank() for m in METHODS for b in BASES}}
    # Audit the exact-prefix evaluator against the original merge on the very
    # same detections, separately from cross-run detector/flow reproducibility.
    legacy={m:{str(b):[Counter() for _ in OLD_GRID] for b in BASES} for m in OLD} if old is not None else None
    for k,im,gt,i in records:
        z=time.monotonic();p,meta=det.infer(im,SIZE);timing['full']+=time.monotonic()-z
        rows.append((k,im,gt,p,meta));ident.append(i)
    assert ident==ref['identity'] and all(b[0]==a[0]+1 for a,b in zip(rows,rows[1:]))
    assert len({r[1].shape for r in rows})==1
    z=time.monotonic();pp=projections([r[1] for r in rows],[r[3] for r in rows]);timing['flow']+=time.monotonic()-z
    for t,(key,im,gt,raw,meta) in enumerate(rows):
        h,w=im.shape[:2];z=time.monotonic()
        q,d=pool(raw,pp[t],t,w,h);diag.update(d)
        timing['planning']+=time.monotonic()-z;z=time.monotonic()
        schedules,local,d=recheck(im,q,lambda a,b:det.infer(a,b)[0])
        timing['crop']+=time.monotonic()-z;diag.update(d)
        diag['frames_with_query']+=int(bool(schedules['product']))
        g,hit=matched(gt,raw[raw[:,4]>=.4]);missing=~hit
        diag['raw_missing']+=int(missing.sum())
        for s in ('product','mean'):
            seed=coverage(g,[r['seed'] for r in schedules[s]])
            loc=coverage(g,[r['box'][:4] for r in local[s]])
            diag[s+'_seed_cover']+=int((missing&seed).sum())
            diag[s+'_crop_cover']+=int((missing&loc).sum())
        measure=lambda p:metric(gt,p,meta,False)[0]
        z=time.monotonic()
        add_prefix(tabs['raw'],np.empty((0,5)),raw,measure)
        for m in METHODS:
            v=local['mean' if m in MEAN_SCHEDULE else 'product']
            for b in BASES:
                original=raw[raw[:,4]>=b].astype(float)
                p=output(raw,v,b,m,0)
                assert np.array_equal(p[:len(original)],original)
                add_prefix(tabs[f'{m}:{b}'],original,p[len(original):],measure)
        if legacy is not None:
            for m in OLD:
                v=local['mean' if m in MEAN_SCHEDULE else 'product']
                for b in BASES:
                    p=output(raw,v,b,m,0)
                    n=int((raw[:,4]>=b).sum())
                    for j,t0 in enumerate(OLD_GRID):
                        direct=legacy_output(raw,v,b,m,t0)
                        prefix=np.vstack((p[:n],p[n:][p[n:,4]>=t0]))
                        assert np.array_equal(direct,prefix),('same-input merge/prefix mismatch',ref['clip'],key,m,b,t0)
                        legacy[m][str(b)][j].update(measure(direct))
        timing['exact_metrics']+=time.monotonic()-z
        if (t+1)%12==0:print('CONFIRM_FRAME',ref['clip'],t+1,len(rows),flush=True)
    for t,q in zip(RAW_GRID,ref['curves']['raw']):
        a=at(tabs['raw'],t);assert a=={k:q[k] for k in a},('raw replay',t,a,q)
    if old is not None:
        assert old['identity']==ident and old['raw_replay_exact']
        assert old['identity_sha']==digest(ident)
        discrepancies=[]
        for m in OLD:
            for b in BASES:
                for j,(t,q) in enumerate(zip(OLD_GRID,old['curves'][m][str(b)])):
                    exact=at(tabs[f'{m}:{b}'],t)
                    direct=dict(legacy[m][str(b)][j])
                    assert exact==direct,('same-input metric/event mismatch',ref['clip'],m,b,t,exact,direct)
                    if direct!=q:
                        discrepancies.append(dict(method=m,base=b,threshold=t,previous=q,current=direct))
        query_keys=('product_queries','mean_queries','product_returned','mean_returned','same_query_ids','physical_crop_calls','seed_count','supported','valid_pool')
        query_changes={k:dict(previous=old['diagnostics'][k],current=diag[k]) for k in query_keys if diag[k]!=old['diagnostics'][k]}
        print('CONFIRM_REPLAY_AUDIT',json.dumps(dict(clip=ref['clip'],same_input_prefix_exact=True,previous_curve_differences=len(discrepancies),examples=discrepancies[:8],query_changes=query_changes,opencv=cv2.__version__,numpy=np.__version__,torch=str(torch.__version__))),flush=True)
        assert not discrepancies and not query_changes,('cross-run window replay mismatch',ref['clip'],len(discrepancies),query_changes)
    return dict(clip=ref['clip'],frames=len(ident),identity=ident,identity_sha=digest(ident),
        tables=tabs,diagnostics=diag,timing=timing,raw_replay_exact=True,window_replay_exact=old is not None)

def get_mot17(root,group,ref):
    from trackers import download_dataset
    from run_visual import mot_frames
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(root))
    root=root/'mot17'/'val';files=mot_frames(root,group)
    g=np.loadtxt(root/f'MOT17-{group}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
    return files,g

def get_mot20(root,group,ref):
    from huggingface_hub import HfApi,hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    repo='Lekim89/MOT20';rev=ref['source_revision'];api=HfApi()
    info=api.dataset_info(repo,revision=rev);assert not info.gated and not info.private and info.sha==rev
    paths=api.list_repo_files(repo,repo_type='dataset',revision=rev)
    gt=[p for p in paths if re.search(r'(?:^|/)train/MOT20-'+group+r'/gt/gt[.]txt$',p)]
    ids={int(i['index']) for c in ref['clips'] for i in c['identity']}
    ims={int(Path(p).stem):p for p in paths if re.search(r'(?:^|/)train/MOT20-'+group+r'/img1/[0-9]+[.](?:jpg|jpeg|png)$',p,re.I) and int(Path(p).stem) in ids}
    assert len(gt)==1 and set(ims)==ids
    fetch=lambda p:hf_hub_download(repo,p,repo_type='dataset',revision=rev,cache_dir=str(root))
    g=np.loadtxt(fetch(gt[0]),delimiter=',',ndmin=2)
    with ThreadPoolExecutor(max_workers=4) as ex:files=dict(zip(ims,ex.map(fetch,ims.values())))
    return files,g

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=('mot17','mot20'),required=True)
    p.add_argument('--group',required=True)
    for k in ('reference','previous','weights','root','output'):p.add_argument('--'+k,type=Path,required=k!='previous')
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    old=json.loads(a.previous.read_text()) if a.previous else None
    ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['frozen_verified'] and ref['weights_sha']==sha(a.weights)==LARGE_SHA
    assert (ref['dataset'],ref['group'])==(a.dataset,a.group) and ref['grid']==list(RAW_GRID)
    assert (old is not None)==(a.dataset=='mot17')
    if old is not None:
        assert old['status']=='COMPLETE' and old['frozen_verified'] and old['reference_sha']==digest(ref)
        assert old['weights_sha']==LARGE_SHA and len(old['clips'])==len(ref['clips'])
    model=YOLO(str(a.weights)).model.float().eval()
    for p in model.parameters():p.requires_grad_(False)
    before={n:v.detach().clone() for n,v in model.state_dict().items()};det=Detector(model)
    out=dict(status='INCOMPLETE',dataset=a.dataset,group=a.group,weights_sha=LARGE_SHA,
        reference_sha=digest(ref),previous_sha=digest(old) if old else None,methods=METHODS,bases=BASES,clips=[],
        scope='Previously observed development groups; exact operating curves, not independent railway validation.')
    atomic(a.output,out)
    files,g={'mot17':get_mot17,'mot20':get_mot20}[a.dataset](a.root,a.group,ref)
    for j,c in enumerate(ref['clips']):
        keys=[i['index'] for i in c['identity']]
        q=score_clip(det,mot_record_generator(files,g,keys),c,old['clips'][j] if old else None)
        out['clips'].append(q);atomic(a.output,out)
        print('CONFIRM_CLIP',a.dataset,a.group,q['frames'],json.dumps(q['diagnostics']),flush=True)
    assert all(torch.equal(v,before[n]) for n,v in model.state_dict().items())
    out.update(status='COMPLETE',frozen_verified=True)
    atomic(a.output,out);print('CONFIRM_COMPLETE',a.dataset,a.group,flush=True)
if __name__=='__main__':main()
