"""High-resolution control for the frozen real RGB pilot. No test tuning.
896^2 is close to 640^2 + 4*320^2 nominal pixels; wall-clock inference
is reported because letterboxing and batching invalidate exact compute equality.
"""
import argparse,json,time,hashlib
from pathlib import Path
import cv2,numpy as np
from run_visual import Detector,mot_frames,match,prefix,curve,pick,FIT,TUNE,TEST,CLIP,BUDGETS
from visual import iou,clip_boxes,suppress,BASE_CONF
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

METHODS=['union_conf','union_lr','union_gb','direct_conf']

def build(scene,role,gt,lo,hi,union=True):
    rows=[];mapping=[];features=[];labels=[];remaining={};base_n=base_tp=0
    for t,(g,l,h) in enumerate(zip(gt,lo,hi)):
        b=l[l[:,4]>=BASE_CONF,:4]
        used=match(g,b);base_n+=len(b);base_tp+=len(used)
        remaining[t]=np.asarray([q for k,q in enumerate(g) if not union or k not in used]).reshape(-1,4)
        p=h.copy()
        if union:
            p=suppress(p)
            p=p[iou(p[:,:4],b).max(axis=1,initial=0)<.5]
        rows.append(p)
        for k,r in enumerate(p):
            x,y,w,z,q=r
            features.append([q,np.log(max(w*z,1)),np.log(max(w/z,1e-6)),iou(r[:4],b).max(initial=0),np.log1p(len(p)),(iou(r[:4],l[:,:4])*l[:,4][None,:]).max(initial=0)])
            labels.append(int(iou(r[:4],remaining[t]).max(initial=0)>=.5))
            mapping.append((t,k))
    return dict(scene=scene,role=role,gt=sum(map(len,gt)),base=base_n,base_tp=base_tp,rows=rows,mapping=mapping,remaining=remaining,X=np.asarray(features).reshape(-1,6),y=np.asarray(labels))

def main(root,weights,out):
    from trackers import download_dataset
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(root))
    root=root/'mot17'/'val';det=Detector(weights);union=[];direct=[];lo_seconds=hi_seconds=0.
    for scene in sorted(FIT|TUNE|TEST):
        f=mot_frames(root,scene);g=np.loadtxt(root/f'MOT17-{scene}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
        g=g[(g[:,6]>0)&(g[:,7]==1)];ks=sorted(f);i=max(0,(len(ks)-CLIP)//2);ks=ks[i:i+CLIP]
        assert len(ks)==CLIP and all(b==a+1 for a,b in zip(ks,ks[1:]))
        frames=[cv2.imread(str(f[k])) for k in ks];assert all(x is not None for x in frames)
        gt=[g[g[:,0]==k,2:6].copy() for k in ks];role='fit' if scene in FIT else 'tune' if scene in TUNE else 'test'
        for size in (640,896):
            sec=det.seconds;p=det(frames,size);p=[clip_boxes(a,b.shape[1],b.shape[0]) for a,b in zip(p,frames)]
            if size==640:lo=p;lo_seconds+=det.seconds-sec
            else:hi=p;hi_seconds+=det.seconds-sec
        union.append(build(scene,role,gt,lo,hi));direct.append(build(scene,role,gt,lo,hi,False))
        print('CONTROL_CLIP',scene,role,union[-1]['base'],union[-1]['base_tp'],len(union[-1]['X']),flush=True)
    X=np.vstack([b['X'] for b in union if b['role']=='fit']);y=np.concatenate([b['y'] for b in union if b['role']=='fit'])
    models={'union_lr':make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=0)).fit(X,y),'union_gb':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,random_state=0).fit(X,y)}
    curves={};ds={}
    for m in METHODS:
        data=direct if m=='direct_conf' else union;ds[m]=data
        for i,b in enumerate(data):
            x=b['X'];s=models[m].predict_proba(x)[:,1] if m in models and len(x) else x[:,0]
            curves[i,m]=prefix(b,s)
    dev=[b for b in union if b['role']=='tune'];test=[b for b in union if b['role']=='test']
    ndev=sum(b['base'] for b in dev);ntest=sum(b['base'] for b in test);dtp=sum(b['base_tp'] for b in dev);ttp=sum(b['base_tp'] for b in test)
    assert (ndev,ntest,ttp,sum(b['gt'] for b in test))==(596,1325,1168,2054),'base reproduction failed'
    results=[]
    for budget in BUDGETS:
        for m in METHODS:
            d=ds[m];is_direct=m=='direct_conf'
            capdev=int(budget*ndev)+(ndev-dtp if is_direct else 0);captest=int(budget*ntest)+(ntest-ttp if is_direct else 0)
            th,dp,df=pick(curve(d,curves,m,'tune'),capdev);tp=fp=0
            for i,b in enumerate(d):
                if b['role']!='test':continue
                s,v=curves[i,m];a,z=map(int,v[int(np.sum(s>=th))]);tp+=a;fp+=z
            _,mt,mf=pick(curve(d,curves,m,'test'),captest)
            if is_direct:dp-=dtp;df-=ndev-dtp;tp-=ttp;fp-=ntest-ttp;mt-=ttp;mf-=ntest-ttp
            results.append(dict(method=m,budget=budget,threshold=th,dev_tp=int(dp),dev_fp=int(df),fixed_tp=tp,fixed_fp=fp,matched_tp=int(mt),matched_fp=int(mf),fp_cap=int(budget*ntest)))
    summary=dict(results=results,base=ntest,base_tp=ttp,gt=sum(b['gt'] for b in test),training=dict(candidates=len(y),positive=int(y.sum())),inference_640_seconds=lo_seconds,inference_896_seconds=hi_seconds,union_seconds=lo_seconds+hi_seconds,seconds=time.monotonic()-start,weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest(),scope='exploratory control on same real MOT17 RGB clips; delta TP/FP vs original 640 baseline; direct model can remove original detections; matched rows descriptive, no test threshold selection')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('CONTROL_SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--weights',default='yolov8n.pt');p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.mot_root,a.weights,a.output)
