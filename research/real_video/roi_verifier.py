"""Bidirectional candidate verification with frozen detector features.
No extra backbone forward, no GT at inference. Classification scores are not
calibrated probabilities. Three nested learned feature sets + confidence control.
"""
import numpy as np
import torch
import torch.nn.functional as F
from visual import iou
from dual_head import unpack
from dual_infer import prepare

PROJ=16
DIM=8+3*2*PROJ
MODES=('union_max','scores','geometry','visual')
DIMS={'scores':5,'geometry':8,'visual':DIM}
GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9,.95,1.01)
FIT=('F:7.8','F:7.12','F:7.13','F:8.3','M:20201120','M:20201224','M:20210305')
TUNE=('F:7.19','F:7.24','M:20201106','M:20210115')
TEST=('F:7.11','F:7.28','F:7.31','F:8.6','M:20201112','M:20201113','M:20210226')
STRESS=('IR:20201029','IR:20201106')

def logit(s):
    s=np.clip(s,.001,.999);return np.log(s/(1-s))

def geometry(raw,head,meta):
    a=np.asarray(raw,float).reshape(-1,5);b=np.asarray(head,float).reshape(-1,5)
    _,_,_,_,w,h=meta;out=[]
    for src,p,q in ((0,a,b),(1,b,a)):
        if not len(p):continue
        sim=iou(p[:,:4],q[:,:4]);support=sim**2*q[None,:,4]
        if len(q):
            ix=support.argmax(1);m=sim.max(1);other=q[ix,4]*(support.max(1)>0)
        else:m=np.zeros(len(p));other=m.copy()
        z=support.max(1,initial=0)
        out.append(np.column_stack((logit(p[:,4]),np.full(len(p),src),other,m,z,
              np.log(np.maximum(p[:,2]/w,1e-6)),np.log(np.maximum(p[:,3]/h,1e-6)),
              np.log(np.maximum(p[:,2]/np.maximum(p[:,3],1e-6),1e-6)))))
    return np.vstack((a,b)),np.vstack(out) if out else np.empty((0,8))

def projection(channels,level):
    r=np.random.default_rng(20261208+level).standard_normal((channels,PROJ))
    return torch.tensor(r/np.maximum(np.linalg.norm(r,axis=0),1e-12),dtype=torch.float32)

@torch.inference_mode()
def roi_features(maps,index,boxes,meta,size):
    # Sample actual content (including clipped border context), no padding
    # artifacts from outside the source image. Feature coordinates use the
    # usual align_corners=False normalized grid convention.
    if not len(boxes):return np.empty((0,3*2*PROJ))
    assert len(maps)==3
    x,y,sx,sy,w,h=meta
    p=np.asarray(boxes,float)[:,:4]
    inner=np.array([(u,v) for u in (.2,.5,.8) for v in (.2,.5,.8)])
    ring=np.array([(u,v) for u in (-.25,.5,1.25) for v in (-.25,.5,1.25) if (u,v)!=(.5,.5)])
    def grid(offsets):
        v=p[:,None,:2]+p[:,None,2:4]*offsets[None,:,:]
        v[:,:,0]=np.clip(v[:,:,0]*sx+x,x+.5,x+w*sx-.5)
        v[:,:,1]=np.clip(v[:,:,1]*sy+y,y+.5,y+h*sy-.5)
        return torch.as_tensor(2*v/size-1,dtype=torch.float32)[None]
    gi,go=grid(inner),grid(ring);out=[]
    for level,f in enumerate(maps):
        f=f[index:index+1].float()
        i=F.grid_sample(f,gi,align_corners=False,padding_mode='border').mean(-1)[0].T
        o=F.grid_sample(f,go,align_corners=False,padding_mode='border').mean(-1)[0].T
        p=projection(f.shape[1],level).to(f.device)
        out.extend(((F.normalize(i,dim=1)@p).cpu().numpy(),(F.normalize(i-o,dim=1)@p).cpu().numpy()))
    a=np.concatenate(out,axis=1);assert np.isfinite(a).all();return a

@torch.inference_mode()
def extract(det,images):
    X,meta=prepare(images,det.size);saved=[]
    def capture(module,args):saved.append(tuple(args[0]))
    hook=det.base.model[-1].register_forward_pre_hook(capture)
    try:a=det.base(X)
    finally:hook.remove()
    assert len(saved)==1
    maps=saved[0];b=det.adapted.model[-1](list(maps))
    raw=unpack(a[0] if isinstance(a,tuple) else a,meta,det.size)
    head=unpack(b[0] if isinstance(b,tuple) else b,meta,det.size)
    rows=[]
    for j,(r,h,m) in enumerate(zip(raw,head,meta)):
        p,z=geometry(r,h,m)
        f=np.column_stack((z,roi_features(maps,j,p,m,det.size)))
        assert f.shape==(len(p),DIM) and np.isfinite(f).all()
        rows.append(dict(raw=r,head=h,boxes=p,features=f))
    return rows,X,meta

def targets(boxes,gt):
    # Proxy label for fitting, not final detection TP matching.
    return (iou(boxes[:,:4],gt[:,2:6]).max(1,initial=0)>=.5).astype(int)

def fit_models(shards):
    from sklearn.linear_model import LogisticRegression
    assert tuple(s['identity']['group'] for s in shards)==FIT
    assert all(s['identity']['role']=='fit' and s['status']=='COMPLETE' for s in shards)
    xx=[];yy=[];ww=[]
    for s in shards:
        x=np.asarray(s['features'],float).reshape(-1,DIM);y=np.asarray(s['targets'],int)
        assert len(x)==len(y) and np.isfinite(x).all()
        if len(y):xx.append(x);yy.append(y);ww.append(np.full(len(y),1/len(y)))
    X=np.vstack(xx);y=np.concatenate(yy);w=np.concatenate(ww);w*=len(w)/w.sum()
    assert min(np.bincount(y,minlength=2))>=20,'insufficient positive/negative fit candidates'
    models={}
    for m,d in DIMS.items():
        a=X[:,:d];mean=np.average(a,axis=0,weights=w)
        scale=np.sqrt(np.average((a-mean)**2,axis=0,weights=w));scale=np.where(scale>1e-6,scale,1.)
        clf=LogisticRegression(C=.1,max_iter=500,solver='lbfgs',random_state=42).fit((a-mean)/scale,y,sample_weight=w)
        models[m]=dict(mean=mean.tolist(),scale=scale.tolist(),coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]))
    return dict(models=models,fit_candidates=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),fit_groups=list(FIT),dimensions=DIMS,regularization_C=.1)

def scores(row,models):
    from scipy.special import expit
    z=row['features'];s={'union_max':row['boxes'][:,4]}
    for m,d in DIMS.items():
        p=models[m];s[m]=expit(((z[:,:d]-p['mean'])/p['scale'])@np.asarray(p['coef'])+p['intercept'])
    return s

def select(boxes,score,t):
    # A common NMS rule for all four competing candidate scores. Unlike
    # the previous additive gate, any original box may be rejected.
    p=np.asarray(boxes,float).reshape(-1,5).copy();s=np.asarray(score,float)
    assert len(s)==len(p) and np.isfinite(s).all()
    p[:,4]=s;idx=np.flatnonzero(s>=t);out=[]
    for k in idx[np.argsort(-s[idx],kind='stable')]:
        r=p[k]
        if iou(r[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<.5:out.append(r)
    return np.asarray(out,float).reshape(-1,5)
