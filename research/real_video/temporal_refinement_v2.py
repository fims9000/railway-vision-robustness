"""FP-first refinement v2: natural candidate prevalence, one-to-one
supervision, conservative bidirectional residual and separate quality.
No label injection, geometry updates, or score-based temporal acceptance.
"""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from temporal_refinement import (RefinementHead,context_plan,pack,target_rows,iou,nms,clip_boxes)

MODES=('spatial','attention','product')
SEEDS=(42,43)
GRID=(.001,.005,.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)
MAX_RESIDUAL=2.0

class ConservativeHead(RefinementHead):
    def __init__(self,dim,mode):
        super().__init__(dim,mode)
        for p in self.reg.parameters():p.requires_grad_(False)
    def forward(self,p):
        out=super().forward(p)
        out['logit']=out['base_logit']+MAX_RESIDUAL*torch.tanh(out['cls_raw'])
        out['delta']=torch.zeros_like(out['delta'])
        return out

def supervision(row):
    boxes=np.asarray(row['boxes'],float);gt=np.asarray(row['gt'],float).reshape(-1,9)
    target=target_rows(boxes,gt,row['meta'])
    valid=gt[(gt[:,6]>0)&(gt[:,7]==1)]
    ignored=gt[~((gt[:,6]>0)&(gt[:,7]==1))]
    sim=iou(boxes[:,:4],valid[:,2:6])
    mx=sim.max(1,initial=0)
    # A true match takes priority over overlapping ignored annotations.
    ok=(iou(boxes[:,:4],ignored[:,2:6],ioa=True).max(1,initial=0)<.25)|(mx>=.5)
    native=np.arange(len(boxes))<row['stats']['native']
    strong=native&(boxes[:,4]>=.4)
    decision=np.zeros(len(boxes),np.float32)
    if len(boxes) and len(valid):
        edge=(sim>=.5)&ok[:,None]
        # Maximum cardinality first, then preference for a native true
        # detection, then overlap and prior score. No inference-time rule.
        reward=edge*(1000+2*strong[:,None]+sim+.1*boxes[:,4,None])
        a,b=linear_sum_assignment(-reward)
        keep=edge[a,b];decision[a[keep]]=1
        assert int(decision.sum())<=len(valid)
    target.update(decision=decision,decision_valid=ok,quality_all=mx.astype(np.float32),
                  preserve_positive=strong&(decision>0),preserve_background=ok&(mx<.1)&(boxes[:,4]<.01))
    return target

def no_context(row,t):
    from temporal_refinement import K
    n=len(row['boxes'])
    return (np.full((n,K),-1,np.int32),np.full((n,K),-1,np.int32),np.zeros((n,K,7),np.float32))

def plans(rows,still=False):
    return [(no_context(r,t),no_context(r,t)) if still else
            (context_plan(rows,t,True),context_plan(rows,t,False)) for t,r in enumerate(rows)]

def objective(out,p):
    t=p['target'];use=t['decision_valid'];y=t['decision'];z=out['logit']
    zero=z.sum()*0
    b=F.binary_cross_entropy_with_logits(z,y,reduction='none')
    # Every valid candidate is included once: no 50/50 class normalization.
    cls=b[use].mean() if bool(use.any()) else zero
    neg=use&(y==0)
    hard=b[neg].topk(min(32,int(neg.sum()))).values.mean() if bool(neg.any()) else zero
    quality=F.binary_cross_entropy_with_logits(out['quality'][use],t['quality_all'][use]) if bool(use.any()) else zero
    delta=z-out['base_logit']
    a=t['preserve_positive'];b0=t['preserve_background']
    protect=F.relu(-delta[a]).square().mean() if bool(a.any()) else zero
    background=F.relu(delta[b0]).square().mean() if bool(b0.any()) else zero
    mask=p['assoc_mask']
    assoc=F.binary_cross_entropy_with_logits(out['pair_logits'][mask],p['assoc_target'][mask][:,None].expand(-1,3)) if bool(mask.any()) else zero
    loss=cls+.25*hard+.15*quality+.15*protect+.15*background+.1*assoc
    return loss,dict(classification=float(cls.detach()),hard_negative=float(hard.detach()),
        quality=float(quality.detach()),preserve_positive=float(protect.detach()),
        preserve_background=float(background.detach()),association=float(assoc.detach()))

@torch.no_grad()
def predict(head,rows,t,plan):
    r=rows[t];b=r['boxes'].astype(float).copy()
    if not len(b):return np.empty((0,5))
    p=pack(rows,t,np.arange(len(b)),plan);o=head(p)
    assert bool((o['delta']==0).all())
    b[:,4]=o['logit'].sigmoid().cpu().numpy()
    return nms(clip_boxes(b,*r['meta'][4:]))

def validation_key(by_group,epoch):
    # Fixed .4 validation checkpoint choice. The epoch-zero raw reference
    # is reported, not eligible as a trained model.
    return (sum(max(0,g['raw']['tp']-g['head']['tp']) for g in by_group.values()),
            sum(max(0,g['head']['fp']-g['raw']['fp']) for g in by_group.values()),
            sum(g['head']['fp'] for g in by_group.values()),
            -sum(g['head']['tp'] for g in by_group.values()),epoch)
