"""New real-image rescoring at fixed high-resolution detector budget.
Scene-disjoint fit/tune/evaluation. No previous test outputs select thresholds.
"""
import argparse,json,hashlib,time,sys
from pathlib import Path
from collections import defaultdict
import cv2,numpy as np,joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.optimize import linear_sum_assignment
from run_visual import Detector,mot_frames,FIT,TUNE,TEST,BASE_CONF
from visual import iou,clip_boxes
from motion import features

CLIP=48
BUDGETS=(.0,.01,.02)
METHODS=['raw','spatial_lr','static_lr','flow_lr','joint_lr','spatial_gb','static_gb','flow_gb','joint_gb']
COLS={m:(list(range(8)) if m.startswith('spatial') else list(range(16)) if m.startswith('static') else list(range(8))+list(range(16,24)) if m.startswith('flow') else list(range(24))) for m in METHODS if m!='raw'}
SHA='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'

def prepare(scene,clip,role,frames,gts,det):
    before=det.seconds;raw=det(frames,896);infer=det.seconds-before
    raw=[clip_boxes(a,im.shape[1],im.shape[0]) for a,im in zip(raw,frames)]
    start=time.monotonic();X,mapping=features(frames,raw);post=time.monotonic()-start
    valid=[];ignored=[]
    for g in gts:
        # Valid scored pedestrian class 1 and valid annotation flag. Other
        # marked distractors and ignored pedestrian GT are not scored.
        yes=(g[:,6]>0)&(g[:,7]==1)
        no=((g[:,6]<=0)&(g[:,7]==1))|np.isin(g[:,7],[2,7,8,12])
        valid.append(g[yes,2:6]);ignored.append(g[no,2:6])
    matches=[];keep=[];labels=[]
    for t,k in mapping:
        b=raw[t][k,:4];hits=np.flatnonzero(iou(b,valid[t])[0]>=.5).tolist()
        skip=not hits and iou(b,ignored[t]).max(initial=0)>=.5
        matches.append((t,hits));keep.append(not skip);labels.append(bool(hits))
    b=dict(scene=scene,clip=clip,role=role,X=X,y=np.asarray(labels,int),keep=np.asarray(keep,bool),matches=matches,gt=sum(map(len,valid)),raw_count=len(X),infer_seconds=infer,post_seconds=post)
    b['base_tp'],b['base_fp']=at(prefix(b,X[:,0]),BASE_CONF)
    return b

def prefix(b,score):
    order=np.argsort(-score,kind='stable');order=order[b['keep'][order]]
    links=defaultdict(list);owner=defaultdict(dict);tp=0;vals=[(0,0)]
    for k in order:
        t,hit=b['matches'][k];idx=len(links[t]);links[t].append(hit)
        def aug(i,seen):
            for j in links[t][i]:
                if j in seen:continue
                seen.add(j)
                if j not in owner[t] or aug(owner[t][j],seen):owner[t][j]=i;return True
            return False
        tp+=int(aug(idx,set()));vals.append((tp,len(vals)-tp))
    return score[order],np.asarray(vals,dtype=int)

def at(c,th):
    s,v=c;return tuple(map(int,v[int(np.sum(s>=th))]))

def learn(data):
    d=[b for b in data if b['role']=='fit']
    X=np.vstack([b['X'][b['keep']] for b in d]);y=np.concatenate([b['y'][b['keep']] for b in d]);assert len(set(y))==2
    models={}
    for m,c in COLS.items():
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=0)) if m.endswith('_lr') else HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1.,random_state=0)
        models[m]=clf.fit(X[:,c],y)
    return models,dict(n=len(y),positive=int(y.sum()))

def scores(b,models,m):
    X=b['X'];return X[:,0] if m=='raw' or not len(X) else models[m].predict_proba(X[:,COLS[m]])[:,1]

def aggregate(data,cc,m,role):
    z=[cc[i,m] for i,b in enumerate(data) if b['role']==role and len(cc[i,m][0])]
    if not z:return np.array([[1.01,0,0]])
    s=np.concatenate([a for a,v in z]);v=np.vstack([np.diff(v,axis=0) for a,v in z]);o=np.argsort(-s,kind='stable');s=s[o];v=np.cumsum(v[o],axis=0)
    k=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1];return np.vstack([[1.01,0,0],np.c_[s[k],v[k]]])

def pick(c,cap):
    a=c[c[:,2]<=cap];i=np.lexsort((-a[:,0],a[:,2],-a[:,1]))[0]
    return a[i].tolist()

def evaluate(data,models,policy=None):
    cc={(i,m):prefix(b,scores(b,models,m)) for i,b in enumerate(data) for m in METHODS}
    if policy is None:
        dev=[b for b in data if b['role']=='tune'];assert dev
        policy={}
        for budget in BUDGETS:
            # One threshold must meet the observed FP cap in every tune scene.
            # Threshold learned from tuning only; not a test budget guarantee.
            gg=sorted({b['scene'] for b in dev});thresholds={}
            for m in METHODS:
                th=[]
                for g in gg:
                    d=[dict(b,role='group' if b['role']=='tune' and b['scene']==g else 'other') for b in data];ss=[b for b in d if b['role']=='group']
                    fp=sum(b['base_fp'] for b in ss);n=sum(b['base_tp']+b['base_fp'] for b in ss)
                    th.append(pick(aggregate(d,cc,m,'group'),fp+int(budget*n))[0])
                thresholds[m]=max(th)
            sums={m:tuple(np.sum([at(cc[i,m],thresholds[m]) for i,b in enumerate(data) if b['role']=='tune'],axis=0)) for m in METHODS}
            selected=max(METHODS,key=lambda m:(sums[m][0],-sums[m][1],-METHODS.index(m)))
            policy[str(budget)]=dict(method=selected,thresholds=thresholds)
    test=[b for b in data if b['role']=='test'];n=sum(b['base_tp']+b['base_fp'] for b in test);bt=sum(b['base_tp'] for b in test);bf=sum(b['base_fp'] for b in test);gt=sum(b['gt'] for b in test)
    rows=[];per=[]
    for budget in BUDGETS:
        cap=bf+int(budget*n);p=policy[str(budget)]
        for m in METHODS:
            th=p['thresholds'][m];total=[]
            for i,b in enumerate(data):
                if b['role']!='test':continue
                t,f=at(cc[i,m],th);total.append((t,f));per.append(dict(scene=b['scene'],clip=b['clip'],method=m,budget=budget,threshold=th,base_tp=b['base_tp'],base_fp=b['base_fp'],gt=b['gt'],tp=t,fp=f))
            tp,fp=map(int,np.sum(total,axis=0));_,mt,mf=pick(aggregate(data,cc,m,'test'),cap)
            rows.append(dict(method=m,budget=budget,selected=p['method'],threshold=th,tp=tp,fp=fp,fn=gt-tp,delta_tp=tp-bt,delta_fp=fp-bf,matched_tp=int(mt),matched_fp=int(mf),cap=cap))
    return dict(base_tp=bt,base_fp=bf,gt=gt,policy=policy,results=rows,per_clip=per)

def mot17(root,det):
    from trackers import download_dataset
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(root))
    root=root/'mot17'/'val';data=[]
    for scene in sorted(FIT|TUNE|TEST):
        f=mot_frames(root,scene);g=np.loadtxt(root/f'MOT17-{scene}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
        ks=sorted(f);assert len(ks)>=2*CLIP+64
        for name,keys in [('first',ks[:CLIP]),('last',ks[-CLIP:])]:
            assert all(b==a+1 for a,b in zip(keys,keys[1:]))
            ims=[cv2.imread(str(f[k])) for k in keys];assert all(x is not None for x in ims)
            gt=[g[g[:,0]==k] for k in keys];assert sum(len(x) for x in gt)>0
            role='fit' if scene in FIT else 'tune' if scene in TUNE else 'test'
            b=prepare(scene,name,role,ims,gt,det);data.append(b);print('MOTION_CLIP',json.dumps({k:b[k] for k in ['scene','clip','role','gt','base_tp','base_fp','raw_count','infer_seconds','post_seconds']}),flush=True)
    return data

def external(root,det):
    # Access only public training annotations, never official test labels.
    # Use individual image files from a public research mirror, not full 6.8GB.
    from huggingface_hub import HfApi,hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    import re
    repo='Lekim89/MOT20';api=HfApi();info=api.dataset_info(repo);rev=info.sha
    assert not info.gated and not info.private
    files=api.list_repo_files(repo,repo_type='dataset',revision=rev);data=[]
    print('MOT20_SOURCE',json.dumps(dict(repo=repo,revision=rev,files=len(files),examples=files[:12])),flush=True)
    for scene in ['01','02','03','05']:
        gfiles=[p for p in files if re.search(r'(?:^|/)train/MOT20-'+scene+r'/gt/gt[.]txt$',p)]
        imagefiles=[p for p in files if re.search(r'(?:^|/)train/MOT20-'+scene+r'/img1/[0-9]+[.](?:jpg|jpeg|png)$',p,re.I)]
        if len(gfiles)!=1 or len(imagefiles)<CLIP:raise FileNotFoundError(f'public raw layout missing for {scene}: gt={len(gfiles)} images={len(imagefiles)}')
        def fetch(p):return hf_hub_download(repo,p,repo_type='dataset',revision=rev,cache_dir=str(root))
        g=np.loadtxt(fetch(gfiles[0]),delimiter=',',ndmin=2);assert g.shape[1]>=8
        files_sorted=sorted(imagefiles,key=lambda p:int(Path(p).stem));a=(len(files_sorted)-CLIP)//2;paths=files_sorted[a:a+CLIP];ks=[int(Path(p).stem) for p in paths];assert all(b==a+1 for a,b in zip(ks,ks[1:]))
        with ThreadPoolExecutor(max_workers=6) as pool:local=list(pool.map(fetch,paths))
        ims=[cv2.imread(p) for p in local];assert all(x is not None for x in ims);gt=[g[g[:,0]==k] for k in ks];assert sum(len(x) for x in gt)>0
        b=prepare(scene,'center','test',ims,gt,det);data.append(b);print('EXTERNAL_CLIP',json.dumps({k:b[k] for k in ['scene','clip','role','gt','base_tp','base_fp','raw_count','infer_seconds','post_seconds']}),flush=True)
    return data,dict(repo=repo,revision=rev)

def main(root,weights,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);det=Detector(weights)
    data=mot17(root,det);sha=hashlib.sha256(Path(weights).read_bytes()).hexdigest();assert sha==SHA
    models,meta=learn(data);s=evaluate(data,models);s.update(training=meta,weights_sha256=sha,clips=[{k:b[k] for k in ['scene','clip','role','gt','base_tp','base_fp','raw_count','infer_seconds','post_seconds']} for b in data])
    (out/'mot17.json').write_text(json.dumps(s,indent=2));joblib.dump(dict(models=models,policy=s['policy'],weights_sha256=sha),out/'model.joblib');print('MOTION_SUMMARY',json.dumps({k:v for k,v in s.items() if k!='per_clip'}),flush=True)
    # Group-wise leave-one-scene-out evaluation, fixed cyclic two tune groups.
    # All test scene features/labels excluded from each fold's model fit and tuning.
    scenes=sorted({b['scene'] for b in data});folds=[]
    for i,held in enumerate(scenes):
        tune={scenes[(i+1)%len(scenes)],scenes[(i+2)%len(scenes)]}
        d=[dict(b,role='test' if b['scene']==held else 'tune' if b['scene'] in tune else 'fit') for b in data]
        m,_=learn(d);z=evaluate(d,m);folds.append(dict(held=held,tune=sorted(tune),**z))
    (out/'loso.json').write_text(json.dumps(folds,indent=2))
    oof=[]
    for budget in BUDGETS:
        for m in METHODS+['selected']:
            a=[]
            for f in folds:
                k=f['policy'][str(budget)]['method'] if m=='selected' else m
                a.append(next(r for r in f['results'] if r['method']==k and r['budget']==budget))
            oof.append(dict(budget=budget,method=m,tp=sum(r['tp'] for r in a),fp=sum(r['fp'] for r in a),delta_tp=sum(r['delta_tp'] for r in a),delta_fp=sum(r['delta_fp'] for r in a),scenes_positive=sum(r['delta_tp']>0 and r['delta_fp']<=int(budget*(f['base_tp']+f['base_fp'])) for r,f in zip(a,folds))))
    (out/'loso_summary.json').write_text(json.dumps(oof,indent=2));print('LOSO_SUMMARY',json.dumps(oof),flush=True)
    # External evaluation uses the original frozen models and tuning policy.
    # If raw source is unavailable, preserve the completed MOT17 experiment.
    try:
        ext,src=external(root/'hf_mot20',det);e=evaluate(ext,models,s['policy']);e.update(source=src,clips=[{k:b[k] for k in ['scene','clip','gt','base_tp','base_fp','infer_seconds','post_seconds']} for b in ext]);(out/'mot20.json').write_text(json.dumps(e,indent=2));print('MOT20_SUMMARY',json.dumps({k:v for k,v in e.items() if k!='per_clip'}),flush=True)
    except Exception as e:
        msg=dict(status='EXTERNAL_UNAVAILABLE',error=type(e).__name__+': '+str(e)[:1000]);(out/'mot20_unavailable.json').write_text(json.dumps(msg,indent=2));print('MOT20_ERROR',json.dumps(msg),flush=True)
    print('DONE',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--weights',default='yolov8n.pt');p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.mot_root,a.weights,a.output)
