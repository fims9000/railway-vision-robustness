"""Actual annotated-index MRSI and real MOT video, aggregate-only metrics."""
import argparse,hashlib,json,time,zipfile
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from temporal_features_fuzzy import TemporalDetector,METHODS,GRID,SIZE
from support_shards import atomic,digest
from run_support_shard import sha
from run_remaining_groups import LARGE_SHA
from visual import iou
from temporal_fuzzy_plan import open_source,build,TUNE,EVAL
from run_mrsi import read_label

MOT17=('02','04','05','09','10','11','13')
MOT20=('01','02','03','05')
CLIP=48

def metric(gt,p,meta,has_ids):
    yes=(gt[:,6]>0)&(gt[:,7]==1)
    no=((gt[:,6]<=0)&(gt[:,7]==1))|np.isin(gt[:,7],[2,7,8,12])
    valid=gt[yes];ignore=gt[no,2:6]
    sim=iou(valid[:,2:6],p[:,:4]);ok=sim>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    hit=i[ok[i,j]];tp=len(hit)
    skip=~ok.any(0)&(iou(ignore,p[:,:4]).max(0,initial=0)>=.5)
    fp=len(p)-int(skip.sum())-tp
    assert fp>=0
    q=valid[:,5]*meta[3]<32
    small_tp=int(q[hit].sum())
    o=dict(tp=tp,fp=fp,fn=len(valid)-tp,gt=len(valid),frames=1,small_gt=int(q.sum()),small_tp=small_tp,small_fn=int(q.sum())-small_tp,ignored=int(skip.sum()))
    if has_ids:
        ids=[int(x) for x in valid[:,1]]
        assert len(set(ids))==len(ids)
        return o,{x:(k in hit) for k,x in enumerate(ids)}
    return o,{}

def new_curves():return {m:[Counter() for _ in GRID] for m in METHODS}
def score_clip(det,records,name,has_ids):
    det.reset();curves=new_curves();identity=[];timing=Counter();diag={};contexts=0;last=None;hist={}
    for key,im,gt,identity_row in records:
        if last is not None and key!=last+1:det.reset();hist={}
        pp,meta,sec,ds,used=det.step(im);timing.update(sec);contexts+=int(used)
        for m,v in ds.items():diag.setdefault(m,Counter()).update(v)
        for m,p in pp.items():
            for j,t in enumerate(GRID):
                o,ids=metric(gt,p[p[:,4]>=t],meta,has_ids)
                if has_ids:
                    prev=hist.get((m,j),{})
                    shared=prev.keys()&ids.keys()
                    o.update(adjacent_gt=len(shared),adjacent_both=sum(prev[x] and ids[x] for x in shared),
                        adjacent_loss=sum(prev[x] and not ids[x] for x in shared),
                        adjacent_recovery=sum(not prev[x] and ids[x] for x in shared))
                    hist[m,j]=ids
                curves[m][j].update(o)
        identity.append(identity_row);last=key
    assert identity and contexts<=len(identity)-1
    assert all(v[0]['frames']==len(identity) for v in curves.values())
    return dict(clip=name,identity=identity,frames=len(identity),contexts=contexts,curves=curves,timing=timing,gate_stats=diag)

def mrsi(det,g,plan,out):
    file,f=open_source(g,3500)
    try:
        with zipfile.ZipFile(f) as z:
            p,clips,info=build(z,file['checksum']);assert p==plan
            expected=plan['groups'][g];results=[]
            for c,locked in zip(clips[g],expected['clips']):
                def records():
                    for k in range(0,len(c['rows']),2):
                        rr=c['rows'][k:k+2];f.prefetch(z,[info[x] for _,p,i in rr for x in (p,i)])
                        for index,p,i in rr:
                            b=z.read(i);ann=z.read(p);gt,_,size=read_label(ann)
                            im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
                            assert im is not None and (im.shape[1],im.shape[0])==size
                            yield index,im,gt,dict(id=digest([p,i]),image_sha=hashlib.sha256(b).hexdigest(),label_sha=hashlib.sha256(ann).hexdigest(),index=index)
                        f.blocks.clear()
                q=score_clip(det,records(),locked['id'],False)
                assert [v['id'] for v in q['identity']]==locked['ids']
                results.append(q);atomic(out,dict(status='INCOMPLETE',dataset='mrsi',group=g,role=expected['role'],plan_sha=digest(plan),clips=results,weights_sha=LARGE_SHA,grid=GRID))
                print('TEMPORAL_CLIP',g,len(results),q['frames'],q['contexts'],flush=True)
            assert len(results)==len(expected['clips']) and sum(v['frames'] for v in results)==expected['frames']
            return dict(status='COMPLETE',dataset='mrsi',group=g,role=expected['role'],plan_sha=digest(plan),clips=results,weights_sha=LARGE_SHA,grid=GRID,range_bytes=f.received)
    finally:f.session.close()

def mot_record_generator(files,g,keys):
    for k in keys:
        b=Path(files[k]).read_bytes();im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
        assert im is not None
        gt=g[g[:,0]==k].copy()
        yield k,im,gt,dict(id=digest([str(k),hashlib.sha256(b).hexdigest()]),image_sha=hashlib.sha256(b).hexdigest(),label_sha=digest(gt.tolist()),index=k)

def mot17(det,root,scene,out):
    from trackers import download_dataset
    from run_visual import mot_frames
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(root))
    root=root/'mot17'/'val';files=mot_frames(root,scene)
    g=np.loadtxt(root/f'MOT17-{scene}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
    assert g.shape[1]>=8 and len(files)>=2*CLIP+64
    keys=sorted(files);clip_keys=[('first',keys[:CLIP]),('last',keys[-CLIP:])]
    rows=[]
    for name,ks in clip_keys:
        assert len(ks)==CLIP and all(b==a+1 for a,b in zip(ks,ks[1:]))
        q=score_clip(det,mot_record_generator(files,g,ks),name,True)
        rows.append(q);print('TEMPORAL_CLIP',scene,name,q['frames'],flush=True)
        atomic(out,dict(status='INCOMPLETE',dataset='mot17',group=scene,role='challenge',clips=rows,weights_sha=LARGE_SHA,grid=GRID))
    return dict(status='COMPLETE',dataset='mot17',group=scene,role='challenge',clips=rows,weights_sha=LARGE_SHA,grid=GRID,
        scope='Previously inspected real MOT17 scenes; transfer from MRSI tune only; no independent final claim.')

def mot20(det,root,scene,out):
    from huggingface_hub import HfApi,hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    import re
    repo='Lekim89/MOT20';api=HfApi();info=api.dataset_info(repo);rev=info.sha
    assert not info.gated and not info.private
    paths=api.list_repo_files(repo,repo_type='dataset',revision=rev)
    gt=[p for p in paths if re.search(r'(?:^|/)train/MOT20-'+scene+r'/gt/gt[.]txt$',p)]
    ims=[p for p in paths if re.search(r'(?:^|/)train/MOT20-'+scene+r'/img1/[0-9]+[.](?:jpg|jpeg|png)$',p,re.I)]
    assert len(gt)==1 and len(ims)>=CLIP
    fetch=lambda p:hf_hub_download(repo,p,repo_type='dataset',revision=rev,cache_dir=str(root))
    g=np.loadtxt(fetch(gt[0]),delimiter=',',ndmin=2)
    ims=sorted(ims,key=lambda p:int(Path(p).stem));k=(len(ims)-CLIP)//2;ims=ims[k:k+CLIP]
    ks=[int(Path(p).stem) for p in ims]
    assert all(b==a+1 for a,b in zip(ks,ks[1:]))
    with ThreadPoolExecutor(max_workers=4) as pool:files=dict(zip(ks,pool.map(fetch,ims)))
    q=score_clip(det,mot_record_generator(files,g,ks),'center',True)
    return dict(status='COMPLETE',dataset='mot20',group=scene,role='challenge',clips=[q],weights_sha=LARGE_SHA,grid=GRID,source_revision=rev,
        scope='Previously inspected MOT20 training scenes from public mirror, not independent trackside railway validation.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('mrsi','mot17','mot20'),required=True)
    p.add_argument('--group',required=True)
    for k in ('weights','plan','output','root'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2)
    assert sha(a.weights)==LARGE_SHA
    model=YOLO(str(a.weights)).model.float().eval()
    before={n:v.detach().clone() for n,v in model.state_dict().items()}
    d=TemporalDetector(model)
    if a.dataset=='mrsi':
        assert a.group in TUNE+EVAL
        r=mrsi(d,a.group,json.loads(a.plan.read_text()),a.output)
    elif a.dataset=='mot17':
        assert a.group in MOT17
        r=mot17(d,a.root,a.group,a.output)
    else:
        assert a.group in MOT20
        r=mot20(d,a.root,a.group,a.output)
    assert all(torch.equal(v,before[n]) for n,v in model.state_dict().items())
    r['frozen_verified']=True
    atomic(a.output,r)
    print('TEMPORAL_COMPLETE',a.dataset,a.group,sum(x['frames'] for x in r['clips']),flush=True)
if __name__=='__main__':main()
