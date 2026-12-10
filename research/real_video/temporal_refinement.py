"""Trainable object-level temporal detection head.

Frozen spatial FPN and dense box proposals, BEFORE final class decision/NMS.
Every candidate (including native strong boxes) can be suppressed, promoted
or refined. No GT, tracker IDs or generated boxes in inference inputs.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES=('spatial','attention','minimum','product','lukasiewicz')
GRID=(.001,.005,.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)
K=8
EXTRA_PER_LEVEL=48
D=96
NMS=.6
CAP=300

def iou(a,b,ioa=False):
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    inter=np.maximum(np.minimum(a[:,None,:2]+a[:,None,2:],b[None,:,:2]+b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(-1)
    aa=a[:,2:].prod(-1)[:,None];bb=b[:,2:].prod(-1)[None]
    return inter/np.maximum(aa if ioa else aa+bb-inter,1e-12)

def clip_boxes(a,w,h):
    a=np.asarray(a,float).reshape(-1,5).copy()
    a=a[np.isfinite(a).all(1)&(a[:,2:4]>0).all(1)&(a[:,4]>=0)&(a[:,4]<=1)]
    end=np.clip(a[:,:2]+a[:,2:4],[0,0],[w,h])
    a[:,:2]=np.clip(a[:,:2],[0,0],[w,h]);a[:,2:4]=end-a[:,:2]
    return a[(a[:,2:4]>0).all(1)]

def proposal_bank(dense,raw,meta,level_lengths):
    """Native low-floor boxes plus diverse pre-NMS person hypotheses.
    No GT-based proposal injection. Native boxes are NOT protected at output.
    """
    p=np.asarray(dense,float)
    assert p.ndim==2 and p.shape[0]>=5 and p.shape[1]==sum(level_lengths)
    x,y,sx,sy,w,h=meta
    b=p[:5].T.copy()
    center=b[:,:2].copy()
    b[:,:2]-=b[:,2:4]/2
    b[:,:2]=(b[:,:2]-[x,y])/[sx,sy];b[:,2:4]/=[sx,sy]
    end=np.clip(b[:,:2]+b[:,2:4],[0,0],[w,h]);b[:,:2]=np.clip(b[:,:2],[0,0],[w,h]);b[:,2:4]=end-b[:,:2]
    valid=np.isfinite(b).all(1)&(b[:,2:4]>0).all(1)&(b[:,4]>=0)&(b[:,4]<=1)
    valid&=(center[:,0]>=x)&(center[:,0]<x+w*sx)&(center[:,1]>=y)&(center[:,1]<y+h*sy)
    raw=np.asarray(raw,float).reshape(-1,5)
    assert np.isfinite(raw).all() and (raw[:,2:4]>0).all()
    bank=list(raw.copy());native=len(bank);start=0;counts=[]
    for n in level_lengths:
        ids=np.flatnonzero(valid[start:start+n])+start
        ids=ids[np.argsort(-b[ids,4],kind='stable')[:512]]
        k=0
        for j in ids:
            if k>=EXTRA_PER_LEVEL:break
            if iou(b[j,:4],np.asarray(bank).reshape(-1,5)[:,:4]).max(initial=0)>=.85:continue
            bank.append(b[j].copy());k+=1
        counts.append(k);start+=n
    a=np.asarray(bank,np.float32).reshape(-1,5)
    assert len(a)<=CAP+len(level_lengths)*EXTRA_PER_LEVEL
    assert np.allclose(a[:native],raw,atol=1e-4,rtol=1e-6)
    return a,dict(native=native,extra=sum(counts),extra_by_level=counts)

@torch.no_grad()
def roi_features(maps,boxes,meta,size):
    """Real multiscale interior and surrounding-context FPN features."""
    n=len(boxes);dim=2*sum(v.shape[1] for v in maps)
    if not n:return torch.empty((0,dim),dtype=torch.float32)
    x,y,sx,sy,w,h=meta
    p=np.asarray(boxes,float)[:,:4]
    inner=np.array([(u,v) for u in (.15,.5,.85) for v in (.15,.5,.85)])
    ring=np.array([(u,v) for u in (-.35,.5,1.35) for v in (-.35,.5,1.35) if (u,v)!=(.5,.5)])
    def grid(offsets,dev):
        q=p[:,None,:2]+p[:,None,2:4]*offsets[None]
        q[:,:,0]=np.clip(q[:,:,0]*sx+x,x+.5,x+w*sx-.5)
        q[:,:,1]=np.clip(q[:,:,1]*sy+y,y+.5,y+h*sy-.5)
        return torch.as_tensor(2*q/size-1,dtype=torch.float32,device=dev)[None]
    out=[]
    for f in maps:
        assert f.ndim==4 and f.shape[0]==1
        f=f.float()
        a=F.grid_sample(f,grid(inner,f.device),align_corners=False,padding_mode='border')[0].mean(-1).T
        b=F.grid_sample(f,grid(ring,f.device),align_corners=False,padding_mode='border')[0].mean(-1).T
        norm=lambda z:z/z.square().mean(-1,keepdim=True).add(1e-6).sqrt()
        out.extend((norm(a).clamp(-8,8),norm(a-b).clamp(-8,8)))
    v=torch.cat(out,1).cpu()
    assert v.shape==(n,dim) and bool(torch.isfinite(v).all())
    return v

def normalized(boxes,meta):
    w,h=meta[4:]
    return np.asarray(boxes,np.float32)[:,:4]/np.array([w,h,w,h],np.float32)

def target_rows(boxes,gt,meta):
    """Training labels only; uncertain overlaps are ignored, never automatic background."""
    b=np.asarray(boxes,float).reshape(-1,5);g=np.asarray(gt,float).reshape(-1,9)
    yes=(g[:,6]>0)&(g[:,7]==1)
    valid=g[yes];ignore=g[~yes]
    sim=iou(b[:,:4],valid[:,2:6]);mx=sim.max(1,initial=0)
    j=sim.argmax(1) if len(valid) else np.zeros(len(b),int)
    ignored=iou(b[:,:4],ignore[:,2:6],ioa=True).max(1,initial=0)>=.25
    label=np.full(len(b),-1,np.int64);label[(mx<.1)&~ignored]=0;label[mx>=.5]=1
    reg=(mx>=.3)&((mx>=.5)|~ignored)
    ids=np.full(len(b),-1,np.int64);ids[label==0]=0
    delta=np.zeros((len(b),4),np.float32)
    if len(valid):
        pos=label==1;ids[pos]=valid[j[pos],1].astype(np.int64)
        a=b[:,:4];t=valid[j,2:6]
        delta[:,:2]=(t[:,:2]+t[:,2:4]/2-a[:,:2]-a[:,2:4]/2)/a[:,2:4]
        delta[:,2:]=np.log(t[:,2:4]/a[:,2:4])
        delta=np.clip(delta,-.25,.25)
    return dict(label=label,ids=ids,quality=mx.astype(np.float32),reg=reg,delta=delta)

def context_plan(rows,t,spatial=False):
    """Fixed proposals/neighbor retrieval shared by all learnable gates.
    Similarity and geometry are retrieval hints, not an acceptance rule.
    No label or person-confidence condition on reference tokens.
    """
    a=rows[t];n=len(a['boxes'])
    fi=np.full((n,K),-1,np.int32);ii=fi.copy()
    geo=np.zeros((n,K,7),np.float32)
    if not n:return fi,ii,geo
    aa=normalized(a['boxes'],a['meta']);ac=aa[:,:2]+aa[:,2:]/2
    fa=F.normalize(a['feat'].float()[:,:min(128,a['feat'].shape[1])],dim=1)
    refs=[(t,0,K)] if spatial else [(t-1,0,K//2),(t+1,K//2,K//2)]
    for s,start,k in refs:
        if s<0 or s>=len(rows) or abs(rows[s]['index']-a['index'])!=(0 if spatial else 1):continue
        r=rows[s];m=len(r['boxes'])
        if not m:continue
        bb=normalized(r['boxes'],r['meta']);bc=bb[:,:2]+bb[:,2:]/2
        fb=F.normalize(r['feat'].float()[:,:min(128,r['feat'].shape[1])],dim=1)
        cos=(fa@fb.T).numpy()
        dx=(bc[None]-ac[:,None])/np.maximum(aa[:,None,2:],.025)
        sz=np.log(np.maximum(bb[None,:,2:],1e-6)/np.maximum(aa[:,None,2:],1e-6))
        sim=iou(aa,bb);dist=np.linalg.norm(dx,axis=-1)
        rank=.55*cos+.45*np.exp(-dist/2)
        if spatial:np.fill_diagonal(rank,-np.inf)
        ids=np.argsort(-rank,axis=1,kind='stable')[:,:k]
        for j in range(ids.shape[1]):
            z=ids[:,j];ok=np.isfinite(rank[np.arange(n),z]);i=np.flatnonzero(ok);q=z[ok]
            fi[i,start+j]=s;ii[i,start+j]=q
            geo[i,start+j]=np.column_stack((dx[i,q].clip(-8,8),sz[i,q].clip(-4,4),
                sim[i,q],dist[i,q].clip(0,8),np.full(len(i),s-t)))
    return fi,ii,geo

def pack(rows,t,idx,plan,training=False):
    """Encode each unique reference token only once, not once per pair."""
    idx=np.asarray(idx,int);f,j,geo=plan;f=f[idx];j=j[idx]
    keys=[(t,int(i)) for i in idx];lookup={k:i for i,k in enumerate(keys)}
    assert len(lookup)==len(keys)
    nei=np.zeros(f.shape,np.int64);mask=f>=0
    for a,b in zip(*np.nonzero(mask)):
        key=(int(f[a,b]),int(j[a,b]))
        if key not in lookup:lookup[key]=len(keys);keys.append(key)
        nei[a,b]=lookup[key]
    feat=torch.stack([rows[s]['feat'][i] for s,i in keys]).float()
    geom=np.stack([normalized(rows[s]['boxes'][i:i+1],rows[s]['meta'])[0] for s,i in keys])
    score=np.array([rows[s]['boxes'][i,4] for s,i in keys],np.float32)
    logit=torch.from_numpy(score).clamp(1e-6,1-1e-6).logit()
    out=dict(feat=feat,geometry=torch.from_numpy(geom),logit=logit,n=len(idx),
        neighbor=torch.from_numpy(nei),mask=torch.from_numpy(mask),pair=torch.from_numpy(geo[idx]))
    if training:
        a=rows[t]['targets']
        out['target']={k:torch.from_numpy(v[idx]) for k,v in a.items()}
        ids=np.array([rows[s]['targets']['ids'][i] for s,i in keys])
        left=ids[:len(idx),None];right=ids[nei]
        known=((left>0)&(right>=0))|((right>0)&(left>=0))
        out['assoc_mask']=torch.from_numpy(known&mask)
        out['assoc_target']=torch.from_numpy(((left==right)&(left>0)).astype(np.float32))
    return out

def conjunction(a,b,c,mode):
    if mode in ('spatial','attention'):return c
    if mode=='minimum':return torch.minimum(torch.minimum(a,b),c)
    if mode=='product':return a*b*c
    if mode=='lukasiewicz':return (a+b+c-2).clamp_min(0)
    raise ValueError(mode)

class RefinementHead(nn.Module):
    def __init__(self,dim,mode):
        super().__init__();assert mode in MODES
        self.mode=mode;self.dim=dim
        self.encoder=nn.Sequential(nn.Linear(dim+5,D),nn.LayerNorm(D),nn.SiLU(),nn.Linear(D,D),nn.LayerNorm(D),nn.SiLU())
        self.visual=nn.Sequential(nn.Linear(2*D,48),nn.SiLU(),nn.Linear(48,1))
        self.geometry=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,1))
        self.association=nn.Sequential(nn.Linear(2*D+7,64),nn.SiLU(),nn.Linear(64,1))
        self.value=nn.Linear(D,D)
        self.fuse=nn.Sequential(nn.Linear(3*D+5,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.cls=nn.Linear(96,1);self.quality=nn.Linear(96,1);self.reg=nn.Linear(96,4)
        for h in (self.cls,self.quality,self.reg):nn.init.zeros_(h.weight);nn.init.zeros_(h.bias)

    def forward(self,p):
        g=p['geometry'];z=p['logit'];n=p['n']
        extra=torch.cat((g,z[:,None].clamp(-14,14)/8),-1)
        e=self.encoder(torch.cat((p['feat'],extra),-1))
        cur=e[:n];ref=e[p['neighbor']];a=cur[:,None].expand_as(ref)
        v=torch.cat(((a-ref).abs(),a*ref),-1)
        logits=torch.cat((self.visual(v),self.geometry(p['pair']),self.association(torch.cat((v,p['pair']),-1))),-1)
        q=logits.sigmoid();w=conjunction(q[...,0],q[...,1],q[...,2],self.mode)*p['mask']
        # A unit self/null mass prevents normalization of tiny weights into
        # spurious full-strength reference evidence.
        context=(w[...,None]*self.value(ref)).sum(1)/(1+w.sum(1,keepdim=True))
        u=self.fuse(torch.cat((cur,context,cur-context,extra[:n]),-1))
        quality=self.quality(u).squeeze(-1)
        score=z[:n]+8*torch.tanh(self.cls(u).squeeze(-1))+.5*quality
        delta=.25*torch.tanh(self.reg(u))
        return dict(logit=score,base_logit=z[:n],cls_raw=self.cls(u).squeeze(-1),cls_delta=8*torch.tanh(self.cls(u).squeeze(-1)),quality=quality,delta=delta,pair_logits=logits,weights=w)

def objective(out,p):
    t=p['target'];y=t['label'];use=y>=0
    # Balanced positive/background loss. Negative-only frames still train.
    b=F.binary_cross_entropy_with_logits(out['logit'],y.clamp(0,1).float(),reduction='none')
    terms=[b[y==k].mean() for k in (0,1) if bool((y==k).any())]
    zero=out['logit'].sum()*0
    cls=torch.stack(terms).mean() if terms else zero
    q=F.binary_cross_entropy_with_logits(out['quality'][use],t['quality'][use]) if bool(use.any()) else zero
    reg=F.smooth_l1_loss(out['delta'][t['reg']],t['delta'][t['reg']],beta=.1) if bool(t['reg'].any()) else zero
    mask=p['assoc_mask']
    if bool(mask.any()):
        a=F.binary_cross_entropy_with_logits(out['pair_logits'][mask],p['assoc_target'][mask][:,None].expand(-1,3))
    else:a=zero
    return cls+.25*q+2*reg+.2*a,dict(cls=float(cls.detach()),quality=float(q.detach()),reg=float(reg.detach()),association=float(a.detach()))

def sample_indices(row,seed):
    r=np.random.default_rng(seed);t=row['targets'];y=t['label']
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);reg=np.flatnonzero((y<0)&t['reg'])
    hard=neg[np.argsort(-row['boxes'][neg,4],kind='stable')[:96]]
    easy=np.setdiff1d(neg,hard)
    return np.sort(np.r_[r.permutation(pos)[:128],hard,r.permutation(easy)[:32],r.permutation(reg)[:32]])

def refined_boxes(row,out):
    b=row['boxes'].astype(float).copy()
    d=out['delta'].detach().cpu().numpy();c=b[:,:2]+b[:,2:4]/2+d[:,:2]*b[:,2:4]
    b[:,2:4]*=np.exp(d[:,2:]);b[:,:2]=c-b[:,2:4]/2
    b[:,4]=out['logit'].detach().sigmoid().cpu().numpy()
    return clip_boxes(b,*row['meta'][4:])

def nms(boxes):
    a=np.asarray(boxes,float).reshape(-1,5);ids=np.argsort(-a[:,4],kind='stable');out=[]
    while len(ids) and len(out)<CAP:
        j=ids[0];out.append(a[j]);ids=ids[1:]
        ids=ids[iou(a[j,:4],a[ids,:4])[0]<=NMS]
    return np.asarray(out,float).reshape(-1,5)

@torch.no_grad()
def predict(head,rows,t,plan):
    r=rows[t]
    if not len(r['boxes']):return np.empty((0,5))
    p=pack(rows,t,np.arange(len(r['boxes'])),plan)
    return nms(refined_boxes(r,head(p)))
