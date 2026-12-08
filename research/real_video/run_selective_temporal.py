"""Replay locked development data; no use of GT in selective inference."""
import argparse,hashlib,json,re,time,zipfile
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from selective_temporal import SelectiveDetector,METHODS,PROTECT,GEOMETRY
from temporal_features_fuzzy import GRID
from run_temporal_fuzzy import metric,mot_record_generator,MOT17,MOT20
from temporal_fuzzy_plan import open_source,build,TUNE,EVAL
from run_mrsi import read_label
from support_shards import atomic,digest
from run_support_shard import sha
from run_remaining_groups import LARGE_SHA

def clip(det,records,ref,has_ids):
    det.reset();curves={m:[Counter() for _ in GRID] for m in METHODS}
    identities=[];contexts=0;last=None;hist={};timing=Counter()
    for key,im,gt,identity in records:
        if last is not None and key!=last+1:det.reset();hist={}
        pp,meta,sec,diag,used=det.step(im)
        timing.update(sec);identities.append(identity);contexts+=int(used)
        for m,p in pp.items():
            for j,t in enumerate(GRID):
                o,ids=metric(gt,p[p[:,4]>=t],meta,has_ids)
                if has_ids:
                    prev=hist.get((m,j),{});shared=prev.keys()&ids.keys()
                    o.update(adjacent_gt=len(shared),adjacent_both=sum(prev[x] and ids[x] for x in shared),
                        adjacent_loss=sum(prev[x] and not ids[x] for x in shared),
                        adjacent_recovery=sum(not prev[x] and ids[x] for x in shared))
                    hist[m,j]=ids
                curves[m][j].update(o)
        last=key
    assert identities==ref['identity'] and contexts==ref['contexts']
    # Preserve diagnostic differences instead of choosing favorable replays.
    diffs=[]
    for m in ('raw','product','cosine'):
        for t,q,old in zip(GRID,curves[m],ref['curves'][m]):
            if dict(q)!=old:
                diffs.append(dict(method=m,threshold=t,differences={k:[old.get(k),q.get(k)] for k in set(old)|set(q) if old.get(k)!=q.get(k)}))
    return dict(clip=ref['clip'],frames=len(identities),contexts=contexts,identity_sha=digest(identities),
        curves=curves,timing=timing,replay_exact=not diffs,replay_differences=diffs)

def rail_records(args,reference,det,done):
    plan=json.loads(args.plan.read_text());file,f=open_source(args.group,3000)
    try:
        with zipfile.ZipFile(f) as z:
            p,clips,info=build(z,file['checksum']);assert p==plan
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
                done(clip(det,records(),ref,False))
    finally:f.session.close()

def mot17_records(args,reference,det,done):
    from trackers import download_dataset
    from run_visual import mot_frames
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(args.root))
    root=args.root/'mot17'/'val';files=mot_frames(root,args.group)
    g=np.loadtxt(root/f'MOT17-{args.group}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
    for c in reference['clips']:
        keys=[v['index'] for v in c['identity']]
        done(clip(det,mot_record_generator(files,g,keys),c,True))

def mot20_records(args,reference,det,done):
    from huggingface_hub import HfApi,hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    repo='Lekim89/MOT20';rev=reference['source_revision']
    assert rev=='5fcaa0ef66906b63195a44672ec260d033545ef4'
    api=HfApi();info=api.dataset_info(repo,revision=rev);assert info.sha==rev and not info.gated and not info.private
    paths=api.list_repo_files(repo,repo_type='dataset',revision=rev)
    gt=[p for p in paths if re.search(r'(?:^|/)train/MOT20-'+args.group+r'/gt/gt[.]txt$',p)]
    ims=[p for p in paths if re.search(r'(?:^|/)train/MOT20-'+args.group+r'/img1/[0-9]+[.](?:jpg|jpeg|png)$',p,re.I)]
    files_by_index={int(Path(p).stem):p for p in ims};assert len(gt)==1 and len(files_by_index)==len(ims)
    fetch=lambda p:hf_hub_download(repo,p,repo_type='dataset',revision=rev,cache_dir=str(args.root))
    g=np.loadtxt(fetch(gt[0]),delimiter=',',ndmin=2)
    for c in reference['clips']:
        keys=[v['index'] for v in c['identity']]
        with ThreadPoolExecutor(max_workers=4) as pool:
            files=dict(zip(keys,pool.map(fetch,[files_by_index[k] for k in keys])))
        done(clip(det,mot_record_generator(files,g,keys),c,True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=('mrsi','mot17','mot20'),required=True)
    p.add_argument('--group',required=True)
    for k in ('reference','plan','weights','root','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['frozen_verified'] and ref['dataset']==a.dataset and ref['group']==a.group
    assert ref['grid']==list(GRID) and ref['weights_sha']==sha(a.weights)==LARGE_SHA
    if a.dataset=='mrsi':
        assert a.group in TUNE+EVAL and ref['plan_sha']==digest(json.loads(a.plan.read_text()))
    elif a.dataset=='mot17':assert a.group in MOT17
    else:assert a.group in MOT20
    model=YOLO(str(a.weights)).model.float().eval()
    before={n:v.detach().clone() for n,v in model.state_dict().items()};det=SelectiveDetector(model)
    r=dict(status='INCOMPLETE',dataset=a.dataset,group=a.group,role=ref['role'],weights_sha=LARGE_SHA,
        reference_sha=digest(ref),grid=GRID,protect=PROTECT,geometry=GEOMETRY,clips=[],
        scope='Replay of previously observed development scenes, not independent final evidence.')
    def done(c):
        r['clips'].append(c);atomic(a.output,r)
        print('SELECTIVE_CLIP',a.dataset,a.group,c['clip'],c['frames'],c['replay_exact'],flush=True)
    {'mrsi':rail_records,'mot17':mot17_records,'mot20':mot20_records}[a.dataset](a,ref,det,done)
    assert len(r['clips'])==len(ref['clips'])
    assert all(torch.equal(v,before[n]) for n,v in model.state_dict().items())
    r.update(status='COMPLETE',frozen_verified=True,exact_metric_replay=all(c['replay_exact'] for c in r['clips']))
    atomic(a.output,r);print('SELECTIVE_COMPLETE',a.dataset,a.group,sum(c['frames'] for c in r['clips']),r['exact_metric_replay'],flush=True)
if __name__=='__main__':main()
