"""Real RGB inference and fixed scene split. Model fitting never accesses test labels."""
import argparse,hashlib,json,time,re,sys
from pathlib import Path
from collections import defaultdict
import cv2,numpy as np,joblib
from scipy.optimize import linear_sum_assignment
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from visual import extract,temporal_features,iou,BASE_CONF,LOW_CONF,MAX_CROPS

FIT={'02','04','05'};TUNE={'09'};TEST={'10','11','13'}
CLIP=64
BUDGETS=(.005,.01,.02)
METHODS=['raw','visual_rule','spatial_lr','temporal_lr','joint_lr','spatial_gb','joint_gb']
COLS={'spatial_lr':list(range(9)),'temporal_lr':list(range(5))+list(range(9,16)),'joint_lr':list(range(16)),'spatial_gb':list(range(9)),'joint_gb':list(range(16))}

class Detector:
    def __init__(self,weights):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(2);self.model=YOLO(weights);self.seconds=0.
    def __call__(self,images,size):
        out=[];start=time.monotonic()
        for i in range(0,len(images),8):
            rr=self.model.predict(images[i:i+8],imgsz=size,conf=LOW_CONF,iou=.6,classes=[0],device='cpu',max_det=300,verbose=False)
            for r in rr:
                b=r.boxes.xyxy.cpu().numpy();b[:,2:]-=b[:,:2];out.append(np.c_[b,r.boxes.conf.cpu().numpy()])
        self.seconds+=time.monotonic()-start
        return out

def match(gt,base):
    sim=iou(gt,base);ok=sim>=.5;i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    used={int(a) for a,b in zip(i,j) if ok[a,b]};return used

def prepare(frames,gt,det,scene,role):
    raw,base,tr,rows,diag=extract(frames,det);X,mapping=temporal_features(raw,tr,rows,base)
    remaining={};base_tp=0;gt_total=0
    for t,g in enumerate(gt):
        used=match(g,base[t]);base_tp+=len(used);gt_total+=len(g);remaining[t]=np.asarray([b for j,b in enumerate(g) if j not in used]).reshape(-1,4)
    y=np.array([int(iou(rows[t][j,:4],remaining[t]).max(initial=0)>=.5) for t,j in mapping])
    return dict(scene=scene,role=role,X=X,y=y,rows=rows,mapping=mapping,remaining=remaining,base=sum(map(len,base)),base_tp=base_tp,gt=gt_total,diag=diag)

def fit_models(data):
    X=np.vstack([b['X'] for b in data if b['role']=='fit']);y=np.concatenate([b['y'] for b in data if b['role']=='fit'])
    assert len(set(y))==2,('class support',len(y),int(y.sum()))
    models={}
    for m,c in COLS.items():
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=0)) if m.endswith('_lr') else HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,random_state=0)
        models[m]=clf.fit(X[:,c],y)
    return models,dict(candidates=len(y),positive=int(y.sum()))

def scores(X,models,m):
    if not len(X):return np.empty(0)
    if m=='raw':return np.where(X[:,8]>0,-1.,X[:,0])
    if m=='visual_rule':return np.maximum(X[:,0],X[:,5]*np.sqrt(X[:,6]))
    return models[m].predict_proba(X[:,COLS[m]])[:,1]

def prefix(b,score):
    # Exact incremental maximum-cardinality matching to the residual GT of
    # the fixed baseline; no source IDs or annotations enter ranking.
    order=np.argsort(-score,kind='stable');order=order[score[order]>=0]
    edges=defaultdict(list);owner=defaultdict(dict);tp=0;v=[(0,0)]
    for k in order:
        t,j=b['mapping'][k];hit=np.flatnonzero(iou(b['rows'][t][j,:4],b['remaining'][t])[0]>=.5).tolist();idx=len(edges[t]);edges[t].append(hit)
        def aug(i,seen):
            for z in edges[t][i]:
                if z in seen:continue
                seen.add(z)
                if z not in owner[t] or aug(owner[t][z],seen):owner[t][z]=i;return True
            return False
        tp+=int(aug(idx,set()));v.append((tp,len(v)-tp))
    return score[order],np.asarray(v)

def curve(data,curves,m,role):
    a=[curves[i,m] for i,b in enumerate(data) if b['role']==role and len(curves[i,m][0])]
    if not a:return np.array([[1.01,0,0]])
    s=np.concatenate([x for x,v in a]);v=np.vstack([np.diff(v,axis=0) for x,v in a]);o=np.argsort(-s,kind='stable');s=s[o];v=np.cumsum(v[o],axis=0)
    k=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1];return np.vstack([[1.01,0,0],np.c_[s[k],v[k]]])
def pick(c,cap):
    a=c[c[:,2]<=cap];i=np.lexsort((-a[:,0],a[:,2],-a[:,1]))[0];return a[i].tolist()

def evaluate(data,models,out):
    curves={(i,m):prefix(b,scores(b['X'],models,m)) for i,b in enumerate(data) for m in METHODS}
    ndev=sum(b['base'] for b in data if b['role']=='tune');ntest=sum(b['base'] for b in data if b['role']=='test')
    rr=[];per=[];chosen={}
    for budget in BUDGETS:
        dev={m:pick(curve(data,curves,m,'tune'),int(budget*ndev)) for m in METHODS}
        champion=max(METHODS,key=lambda m:(dev[m][1],-dev[m][2],-METHODS.index(m)));chosen[str(budget)]=dict(method=champion,threshold=dev[champion][0],all_thresholds={m:v[0] for m,v in dev.items()})
        for m in METHODS:
            th,dt,df=dev[m];tp=fp=0
            for i,b in enumerate(data):
                if b['role']!='test':continue
                s,v=curves[i,m];k=int(np.sum(s>=th));a,z=map(int,v[k]);tp+=a;fp+=z
                per.append(dict(scene=b['scene'],method=m,budget=budget,base=b['base'],base_tp=b['base_tp'],gt=b['gt'],added_tp=a,added_fp=z,threshold=th))
            cap=int(budget*ntest);_,atp,afp=pick(curve(data,curves,m,'test'),cap)
            rr.append(dict(method=m,budget=budget,threshold=th,dev_tp=int(dt),dev_fp=int(df),fixed_tp=tp,fixed_fp=fp,fp_cap=cap,matched_tp=int(atp),matched_fp=int(afp),validation_selected=champion))
    return dict(results=rr,per_scene=per,policy=chosen,tune_base=ndev,test_base=ntest,test_base_tp=sum(b['base_tp'] for b in data if b['role']=='test'),test_gt=sum(b['gt'] for b in data if b['role']=='test'))

def mot_frames(root,scene):
    # Official Roboflow Trackers archive is fetched via its documented API.
    # Prefer the exact FRCNN copy; otherwise a unique identical scene frame set.
    for p in [root/f'MOT17-{scene}-FRCNN'/'img1',root/f'MOT17-{scene}'/'img1',root/f'MOT17-{scene}-DPM'/'img1',root/f'MOT17-{scene}-SDP'/'img1']:
        if p.is_dir():
            d={int(x.stem):x for x in p.iterdir() if x.suffix.lower() in {'.jpg','.jpeg','.png'} and x.stem.isdigit()}
            if d:return d
    raise FileNotFoundError(f'no source frames {scene}; directories={list(root.iterdir())[:15]}')

def bench(root,weights,out):
    from trackers import download_dataset
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(root))
    root=root/'mot17'/'val';det=Detector(weights);data=[]
    for scene in sorted(FIT|TUNE|TEST):
        f=mot_frames(root,scene);p=root/f'MOT17-{scene}-FRCNN'/'gt'/'gt.txt'
        g=np.loadtxt(p,delimiter=',',ndmin=2);assert g.shape[1]>=8
        g=g[(g[:,6]>0)&(g[:,7]==1)];assert len(g)>0
        # A fixed centered interval of consecutive available images; choose
        # using image filenames only, not detection performance or labels.
        ks=sorted(f);i=max(0,(len(ks)-CLIP)//2);ks=ks[i:i+CLIP];assert len(ks)==CLIP and all(b==a+1 for a,b in zip(ks,ks[1:]))
        frames=[cv2.imread(str(f[k])) for k in ks];assert all(x is not None for x in frames)
        assert any(int(k) in set(ks) for k in g[:,0])
        gt=[g[g[:,0]==k,2:6].copy() for k in ks]
        role='fit' if scene in FIT else 'tune' if scene in TUNE else 'test'
        b=prepare(frames,gt,det,scene,role);b['diag'].update(scene=scene,role=role,frame_first=ks[0],frame_last=ks[-1],gt=b['gt'],base=b['base'],base_tp=b['base_tp']);data.append(b);print('CLIP',json.dumps(b['diag']),flush=True)
    models,meta=fit_models(data);s=evaluate(data,models,out);s.update(training=meta,clips=[b['diag'] for b in data],inference_seconds=det.seconds,seconds=round(time.monotonic()-start,2),scope='actual MOT17 RGB, newly computed COCO YOLOv8n outputs, exploratory previously inspected scenes; custom scored-person IoU matching including ignored-object predictions as FP; no railway validation',weights=str(weights),weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest() if Path(weights).is_file() else None)
    (out/'summary.json').write_text(json.dumps(s,indent=2));joblib.dump(dict(models=models,policy=s['policy'],weights_sha256=s['weights_sha256']),out/'verifier.joblib');print('VISUAL_SUMMARY',json.dumps({k:v for k,v in s.items() if k!='per_scene'}),flush=True)

def infer(frames_dir,weights,model,out,budget):
    # Only load the trusted artifact produced by this script.
    cfg=joblib.load(model);w=Path(weights)
    if cfg['weights_sha256'] is not None:
        assert w.is_file() and hashlib.sha256(w.read_bytes()).hexdigest()==cfg['weights_sha256'],'wrong detector weights'
    paths=sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
    assert paths;frames=[cv2.imread(str(p)) for p in paths];assert all(im is not None for im in frames)
    det=Detector(weights);raw,base,tr,rows,diag=extract(frames,det);X,mapping=temporal_features(raw,tr,rows,base)
    policy=cfg['policy'][str(budget)];m=policy['method'];th=policy['threshold'];s=scores(X,cfg['models'],m)
    result={str(p.name):[dict(xywh=b.tolist(),source='base') for b in base[t]] for t,p in enumerate(paths)}
    for (t,j),q in zip(mapping,s):
        if q>=th:result[str(paths[t].name)].append(dict(xywh=rows[t][j,:4].tolist(),source='recovered',score=float(q)))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(policy=policy,diagnostics=diag,frames=result),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('benchmark');q.add_argument('--mot-root',type=Path,required=True);q.add_argument('--weights',default='yolov8n.pt');q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('infer');q.add_argument('--frames',type=Path,required=True);q.add_argument('--weights',default='yolov8n.pt');q.add_argument('--model',type=Path,required=True);q.add_argument('--output',type=Path,required=True);q.add_argument('--budget',type=float,choices=BUDGETS,default=.01)
    a=p.parse_args();bench(a.mot_root,a.weights,a.output) if a.cmd=='benchmark' else infer(a.frames,a.weights,a.model,a.output,a.budget)
