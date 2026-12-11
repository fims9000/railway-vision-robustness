"""Causal fuzzy fusion of backbone features BEFORE jointly trained YOLO Neck/Detect.

Frozen backbone; normal dense native Detect predictions and native box/DFL
loss. No secondary candidate score, rescue box, or post-NMS verifier.
"""
import copy
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8DetectionLoss
from temporal_features_fuzzy import level_alignment,warp
from dual_head import unpack

MODES=('native','spatial','attention','product')
SEEDS=(42,43)
LAYERS=(4,6,9)
CHANNELS=(128,256,512)
RANK=16
TRAIN_SIZE=768
EVAL_SIZE=1792
GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)

def graph_step(m,x,ys):
    if m.f!=-1:x=ys[m.f] if isinstance(m.f,int) else [x if j==-1 else ys[j] for j in m.f]
    return m(x)

@torch.no_grad()
def backbone(model,x):
    assert len(model.model)==23 and list(model.model[-1].f)==[15,18,21]
    ys=[]
    for m in model.model[:10]:
        assert m.i==len(ys);x=graph_step(m,x,ys)
        ys.append(x if m.i in LAYERS or m.i in model.save else None)
    a=tuple(ys[j] for j in LAYERS)
    assert tuple(v.shape[1] for v in a)==CHANNELS
    return a

def neck(model,fs):
    ys=[None]*10
    for j,f in zip(LAYERS,fs):ys[j]=f
    x=ys[9]
    for m in model.model[10:-1]:
        assert m.i==len(ys);x=graph_step(m,x,ys)
        ys.append(x if m.i in model.save else None)
    return [ys[j] for j in model.model[-1].f]

class Gate(nn.Module):
    """Same parameters in spatial/attention/product. A signed residual
    from the paired representations can either increase or reduce evidence.
    Invalid temporal pixels have exactly zero contribution.
    """
    def __init__(self,c):
        super().__init__()
        self.proj=nn.Conv2d(c,RANK,1,bias=False)
        self.visual=nn.Conv2d(2*RANK,1,1)
        self.context=nn.Sequential(nn.Conv2d(2*RANK+1,RANK,1),nn.SiLU(),
            nn.Conv2d(RANK,1,3,padding=1))
        self.mix=nn.Sequential(nn.Conv2d(3*RANK+1,RANK,1,bias=False),nn.SiLU(),
            nn.Conv2d(RANK,RANK,3,padding=1,groups=RANK,bias=False),nn.SiLU())
        self.out=nn.Conv2d(RANK,c,1,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,current,reference,q,valid,mode):
        assert current.shape==reference.shape and q.shape==valid.shape
        a=self.proj(current);b=self.proj(reference)
        # Comparison is scale-normalized; correction retains signed features.
        u=F.normalize(a,dim=1,eps=1e-6);v=F.normalize(b,dim=1,eps=1e-6)
        evidence=torch.cat(((u-v).abs(),u*v),1)
        x=self.visual(evidence)
        y=self.context(torch.cat((evidence,q),1))
        if mode=='product':
            w=x.sigmoid()*y.sigmoid()*q*valid
        else:
            # Learned additive-logit attention, same visual/context heads.
            w=(x+y+torch.logit(q.clamp(.001,.999))).sigmoid()*valid
        d=self.out(self.mix(torch.cat((a,b,b-a,q),1)))
        return current+w*d,w

def fuse(model,fs,previous,alignment,mode):
    if mode=='native':return list(fs),[]
    result=[];gates=[]
    for k,(a,gate) in enumerate(zip(fs,model.temporal_gate)):
        if mode=='spatial':
            b=F.avg_pool2d(a,3,1,1,count_include_pad=False)
            q=torch.ones_like(a[:,:1]);valid=q
        elif previous is None or alignment is None:
            result.append(a);gates.append(torch.zeros_like(a[:,:1]));continue
        else:
            grid,q,valid=level_alignment(*alignment,a.shape[-2:])
            b=warp(previous[k],grid)
        v,w=gate(a,b,q,valid,mode);result.append(v);gates.append(w)
    return result,gates

def make_model(base,mode,seed):
    assert mode in MODES and seed in SEEDS
    torch.manual_seed(seed)
    m=copy.deepcopy(base).float().eval()
    m.args=SimpleNamespace(**DEFAULT_CFG_DICT)
    for name,p in m.named_parameters():
        p.requires_grad_(name.startswith('model.') and int(name.split('.')[1])>=10 and '.dfl.' not in name)
    if mode!='native':m.add_module('temporal_gate',nn.ModuleList(Gate(c) for c in CHANNELS))
    return m.eval()

def native_raw(model,fs,previous,alignment,mode):
    a,g=fuse(model,fs,previous,alignment,mode)
    f=neck(model,a);h=model.model[-1]
    raw=[torch.cat((h.cv2[i](v),h.cv3[i](v)),1) for i,v in enumerate(f)]
    return raw,g

def decoded(model,raw):
    return model.model[-1]._inference(raw)

class PersonBCE(nn.Module):
    """Person-only native BCE with an explicit ignored-region mask.
    Never make other annotated classes person-positive. Preserve positive
    assigned targets, even if they overlap an ignored annotation.
    """
    def __init__(self):
        super().__init__();self.allowed=None
    def forward(self,p,t):
        assert self.allowed is not None
        assert p.shape==t.shape and p.ndim==3 and p.shape[-1]==80
        assert self.allowed.shape==p.shape[:2]
        mask=self.allowed|(t[...,0]>0)
        one=F.binary_cross_entropy_with_logits(p[...,0],t[...,0],reduction='none')*mask
        return one[...,None]

def targets(gt,meta,size):
    g=np.asarray(gt,float).reshape(-1,9)
    yes=(g[:,6]>0)&(g[:,7]==1)
    x,y,sx,sy,w,h=meta
    b=g[yes,2:6].copy()
    if len(b):
        b[:,0]=(b[:,0]+b[:,2]/2)*sx+x;b[:,1]=(b[:,1]+b[:,3]/2)*sy+y;b[:,2]*=sx;b[:,3]*=sy
    return dict(batch_idx=torch.zeros(len(b)),cls=torch.zeros((len(b),1)),bboxes=torch.from_numpy((b/size).astype(np.float32))),g[~yes,2:6]

def allowed_cells(raw,ignored,meta,size):
    # Anchor-center exclusion for ambiguous / non-person annotated regions.
    # This is not a completeness guarantee for unannotated people.
    x,y,sx,sy,w,h=meta
    keep=[]
    for r in raw:
        hh,ww=r.shape[-2:]
        cy=(np.arange(hh)+.5)*size/hh;cx=(np.arange(ww)+.5)*size/ww
        yy,xx=np.meshgrid(cy,cx,indexing='ij')
        z=(xx>=x)&(xx<x+w*sx)&(yy>=y)&(yy<y+h*sy)
        for a,b,c,d in ignored:
            z&=~((xx>=x+a*sx)&(xx<x+(a+c)*sx)&(yy>=y+b*sy)&(yy<y+(b+d)*sy))
        keep.append(torch.from_numpy(z.reshape(-1)))
    return torch.cat(keep)[None]

def criterion(model):
    loss=v8DetectionLoss(model);loss.bce=PersonBCE()
    return loss

def objective(loss,raw,gt,meta,size):
    target,ignored=targets(gt,meta,size)
    loss.bce.allowed=allowed_cells(raw,ignored,meta,size).to(raw[0].device)
    target={k:v.to(raw[0].device) for k,v in target.items()}
    value,parts=loss(raw,target)
    v=value.sum()
    assert v.requires_grad and bool(torch.isfinite(v))
    return v,parts.detach()
