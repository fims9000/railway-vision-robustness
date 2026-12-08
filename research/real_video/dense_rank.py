"""Pre-NMS person-logit correction with matched ablations.
Frozen COCO regression and non-person scores. Learn only a bounded residual.
"""
import hashlib,copy,time
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors
from architecture_screen import GRID,FIT,TUNE,TEST,STRESS,TRAIN_SIZE,EVAL_SIZE,BATCH,EPOCHS,make_model,dense_diagnostic
from run_tone_mrsi import make_input
from run_dual_head import direct_counts
from visual import iou
from dual_head import unpack,single_forward,shared_forward,accept
from support_shards import digest

# Equal sampled-example and optimization budgets for correction ablations.
MODES=('visual_bce','visual_focal','visual_hard','visual_rank','score_rank','visual_group_rank')
METHODS=('raw','larger','native_head','native_neck',*MODES)
CHANNELS=(64,128,256)
GAMMA=4.
RANK=16
SOURCE_TRAINING_SHA='76e1898650915210e4e1f33e9928903a6f4acf4b205b2084959a13357c34eb3b'
def xywh(pred):
    a=pred.detach().cpu().float().T.numpy()[:,:4].copy()
    a[:,:2]-=a[:,2:]/2
    return a

@torch.no_grad()
def capture(base,X):
    # The Detect layer mutates its input list. Save feature references first.
    saved=[]
    def hook(m,args):saved.append(tuple(args[0]))
    h=base.model[-1].register_forward_pre_hook(hook)
    try:out=base.eval()(X)
    finally:h.remove()
    assert len(saved)==1 and isinstance(out,tuple) and len(out)==2
    p,raw=out
    assert tuple(v.shape[1] for v in saved[0])==CHANNELS
    f=[];z=[]
    for a,b in zip(saved[0],raw):
        assert a.shape[2:]==b.shape[2:] and b.shape[1]==144
        c=b[:,64:].flatten(2).transpose(1,2).contiguous()
        v=a.flatten(2).transpose(1,2).contiguous()
        v=(v/v.square().mean(-1,keepdim=True).add(1e-6).sqrt()).clamp(-5,5)
        person=c[...,0]
        scores=torch.stack((person,c[...,1:].amax(-1)),-1).div(8).clamp(-2,2)
        f.append(torch.cat((v,scores),-1));z.append(person)
    torch.testing.assert_close(torch.cat(z,1).sigmoid(),p[:,4],rtol=1e-6,atol=1e-7)
    return p,f,z,raw

class Correction(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.blocks=nn.ModuleList(nn.Sequential(nn.Linear(2 if mode=='score_rank' else c+2,RANK),nn.SiLU(),nn.Linear(RANK,1)) for c in CHANNELS)
        for block in self.blocks:
            nn.init.zeros_(block[-1].weight);nn.init.zeros_(block[-1].bias)
    def residual(self,l,f):
        if self.mode=='score_rank':f=f[...,-2:]
        return GAMMA*torch.tanh(self.blocks[l](f).squeeze(-1))
    def correct(self,p,features,logits):
        z=torch.cat([v+self.residual(l,f) for l,(v,f) in enumerate(zip(logits,features))],1)
        out=p.clone();out[:,4]=z.sigmoid()
        return out

def source_boxes(p,meta):
    # Do not discard low-score anchors: preserve original dense index mapping.
    a=xywh(p);x,y,sx,sy,w,h=meta
    a[:,0]=(a[:,0]-x)/sx;a[:,1]=(a[:,1]-y)/sy
    a[:,2]/=sx;a[:,3]/=sy
    end=np.clip(a[:,:2]+a[:,2:],[0,0],[w,h]);a[:,:2]=np.clip(a[:,:2],[0,0],[w,h])
    a[:,2:]=end-a[:,:2]
    valid=np.isfinite(a).all(1)&(a[:,2:]>0).all(1)
    return a,valid

def mining(p,gt,meta,id):
    a,valid=source_boxes(p,meta)
    g=gt[:,2:6];sim=iou(g,a)
    maximum=sim.max(0,initial=0)
    # Positives: up to 8 best-IoU distinct anchors per reference box;
    # if none reach .5, do not manufacture a positive.
    pos=[]
    for q in sim:
        ii=np.flatnonzero(valid&(q>=.5))
        ii=ii[np.argsort(-q[ii],kind='stable')[:8]]
        pos.extend(ii.tolist())
    pos=np.unique(np.asarray(pos,int))
    neg=np.flatnonzero(valid&(maximum<.1))
    probability=p[4].detach().cpu().numpy()
    hardest=neg[np.argsort(-probability[neg],kind='stable')[:128]]
    rng=np.random.default_rng(int(hashlib.sha256(id.encode()).hexdigest()[:16],16))
    random= rng.permutation(neg)[:256]
    easy=rng.permutation(np.setdiff1d(neg,hardest))[:max(0,256-len(hardest))]
    hard=np.union1d(hardest,easy)
    selected=np.unique(np.r_[pos,random,hard])
    assert len(selected)>0 and not np.intersect1d(pos,neg).size
    return dict(indices=selected,y=np.isin(selected,pos),random=np.isin(selected,np.union1d(pos,random)),
                hard=np.isin(selected,np.union1d(pos,hard)),gt=len(g),gt_with_positive=int(((sim[:,valid]>=.5).any(1)).sum()),
                positives=len(pos),negatives=len(neg),selected=len(selected),hard_negatives=len(hardest),random_count=len(random),hard_count=len(hard))

def sampled_frame(p,features,logits,gt,meta,id,group):
    m=mining(p,gt,meta,id)
    ids=m.pop('indices');y=m.pop('y');random=m.pop('random');hard=m.pop('hard')
    blocks=[];start=0
    for f,z in zip(features,logits):
        mask=(ids>=start)&(ids<start+len(z));idx=ids[mask]-start
        blocks.append(dict(f=f[idx].clone(),z=z[idx].clone(),y=torch.from_numpy(y[mask]).float(),
            random=torch.from_numpy(random[mask]),hard=torch.from_numpy(hard[mask])))
        start+=len(z)
    assert sum(len(v['z']) for v in blocks)==len(ids)
    return dict(id=id,group=group,blocks=blocks,audit=m)

def assigned_counts(base,raw,targets):
    # Actual Ultralytics task-aligned assignment, not a surrogate positive rule.
    base.args=SimpleNamespace(**DEFAULT_CFG_DICT);c=v8DetectionLoss(base)
    dist,scores=torch.cat([r.flatten(2) for r in raw],2).split((64,80),1)
    dist=dist.transpose(1,2).contiguous();scores=scores.transpose(1,2).contiguous()
    size=torch.tensor(raw[0].shape[2:],dtype=scores.dtype)*c.stride[0]
    anchors,stride=make_anchors(raw,c.stride,.5)
    t=torch.cat((targets['batch_idx'].reshape(-1,1),targets['cls'].reshape(-1,1),targets['bboxes']),1)
    t=c.preprocess(t,len(scores),size[[1,0,1,0]])
    labels,boxes=t.split((1,4),2);valid=boxes.sum(-1,keepdim=True)>0
    pb=c.bbox_decode(anchors,dist)
    _,_,weight,fg,idx=c.assigner(scores.sigmoid(),pb*stride,anchors*stride,labels,boxes,valid)
    rows=[]
    for j in range(len(scores)):
        g=int(valid[j].sum())
        # idx references padded GT positions in this image.
        assigned=set(idx[j,fg[j]].cpu().tolist())
        weighted=set(idx[j,fg[j]&(weight[j].sum(-1)>0)].cpu().tolist())
        assert all(0<=i<g for i in assigned|weighted)
        rows.append(dict(gt=g,assigned_gt=len(assigned),positive_weight_gt=len(weighted),assigned_anchors=int(fg[j].sum())))
    return rows

def objective(mode,z,d,y):
    # Equal weight to positive/negative means when both are available; negative
    # only frames still contribute. Focal modulation uses the same class weights.
    a=z+d;p=a.sigmoid();pos=y>0;neg=~pos
    loss=F.binary_cross_entropy_with_logits(a,y,reduction='none')
    if mode=='visual_focal':
        pt=torch.where(pos,p,1-p);loss=loss*(1-pt).square()
    terms=[loss[mask].mean() for mask in (pos,neg) if bool(mask.any())]
    cls=torch.stack(terms).mean()
    # Preserve the frozen score on easy labelled examples.
    easy=(pos&(z.sigmoid()>=.5))|(neg&(z.sigmoid()<=.001))
    preserve=d[easy].square().mean() if bool(easy.any()) else d.sum()*0
    rank=d.sum()*0
    if mode in ('visual_rank','score_rank','visual_group_rank'):
        pp=torch.where(pos&(z.sigmoid()<.25))[0]
        nn=torch.where(neg)[0]
        if len(pp) and len(nn):
            pp=pp[torch.argsort(z[pp],stable=True)[:16]]
            nn=nn[torch.argsort(z[nn],descending=True,stable=True)[:32]]
            rank=F.softplus(1-a[pp,None]+a[None,nn]).mean()
    return cls+.05*preserve+.25*rank,dict(cls=float(cls.detach()),rank=float(rank.detach()),preserve=float(preserve.detach()))

def frame_loss(m,row):
    z=[];d=[];y=[]
    field='random' if m.mode in ('visual_bce','visual_focal') else 'hard'
    for l,a in enumerate(row['blocks']):
        q=a[field]
        if not bool(q.any()):continue
        f=a['f'][q];z.append(a['z'][q]);y.append(a['y'][q]);d.append(m.residual(l,f))
    assert z
    return objective(m.mode,torch.cat(z),torch.cat(d),torch.cat(y))

def train_correction(mode,rows,epochs=EPOCHS,batch=BATCH):
    torch.manual_seed(42);m=Correction(mode)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    start=time.monotonic();before=[p.detach().clone() for p in m.parameters()]
    ema={g:1. for g in sorted({r['group'] for r in rows})}
    losses=[];steps=0
    for e in range(epochs):
        order=np.random.default_rng(42+e).permutation(len(rows));vv=[]
        for i in range(0,len(order),batch):
            data=[rows[j] for j in order[i:i+batch]]
            opt.zero_grad(set_to_none=True);v=[frame_loss(m,r)[0] for r in data]
            if mode=='visual_group_rank':
                mean=np.mean(list(ema.values()));w=np.asarray([np.exp(np.clip(ema[r['group']]/max(mean,1e-6)-1,-1,1)) for r in data])
                weight=torch.tensor(w/w.mean(),dtype=v[0].dtype)
                loss=(torch.stack(v)*weight).mean()
                for g in {r['group'] for r in data}:
                    l=np.mean([float(x.detach()) for r,x in zip(data,v) if r['group']==g]);ema[g]=.9*ema[g]+.1*l
            else:loss=torch.stack(v).mean()
            assert torch.isfinite(loss) and loss.requires_grad
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),10.);assert torch.isfinite(norm)
            opt.step();steps+=1;vv.append(float(loss.detach()))
        losses.append(float(np.mean(vv)));print('DENSE_TRAIN',mode,e+1,losses[-1],flush=True)
    delta=float(sum((p.detach()-v).square().sum() for p,v in zip(m.parameters(),before)).sqrt());assert delta>0 and np.isfinite(delta)
    return m.eval(),dict(mode=mode,parameters=sum(p.numel() for p in m.parameters()),steps=steps,losses=losses,parameter_delta_l2=delta,seconds=time.monotonic()-start,group_loss_ema=ema if mode=='visual_group_rank' else None)

def fp_types(gt,p):
    sim=iou(gt[:,2:6],p[:,:4]);ok=sim>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    matched={int(b) for a,b in zip(i,j) if ok[a,b]}
    overlap=sim.max(0,initial=0)
    d=dict(tp=len(matched),fp=len(p)-len(matched),fn=len(gt)-len(matched),duplicate=0,localization=0,background=0)
    for k,v in enumerate(overlap):
        if k not in matched:d['duplicate' if v>=.5 else 'localization' if v>=.1 else 'background']+=1
    assert d['fp']==d['duplicate']+d['localization']+d['background']
    return d

def calibration(shards,training_sha):
    assert tuple(s['identity']['group'] for s in shards)==TUNE
    assert all(s['identity']['role']=='tune' and s['identity']['training_sha']==training_sha and s['status']=='COMPLETE' for s in shards)
    base=np.array([[s['raw25']['tp'],s['raw25']['fp']] for s in shards],int);all_models={}
    for m in METHODS:
        a=np.array([s['grid'][m] for s in shards],int);total=a.sum(0)
        fp_ok=(a[:,:,1]<=base[:,1,None]).all(0)
        keep=(a[:,:,0]>=base[:,0,None]).all(0)&fp_ok
        idx=np.flatnonzero(keep)
        if not len(idx):idx=np.flatnonzero(fp_ok)
        assert len(idx)
        j=max(idx,key=lambda k:(total[k,0],-total[k,1],GRID[k]))
        pool=np.flatnonzero(total[:,1]<=base[:,1].sum())
        k=max(pool,key=lambda k:(total[k,0],-total[k,1],GRID[k]))
        all_models[m]=dict(threshold=GRID[j],tp=int(total[j,0]),fp=int(total[j,1]),
            eligible=bool(keep[j] and (total[j,0]>base[:,0].sum() or total[j,1]<base[:,1].sum())),
            pooled_threshold=GRID[k],pooled_tp=int(total[k,0]),pooled_fp=int(total[k,1]),
            per_group=[dict(group=g,tp=int(a[i,j,0]),fp=int(a[i,j,1]),base_tp=int(base[i,0]),base_fp=int(base[i,1])) for i,g in enumerate(TUNE)])
    valid=[m for m in METHODS if all_models[m]['eligible']]
    chosen=max(valid,key=lambda m:(all_models[m]['tp'],-all_models[m]['fp'],-METHODS.index(m))) if valid else 'raw25'
    return dict(selected=chosen,methods=all_models,training_sha=training_sha,grid=list(GRID),groups=list(TUNE),base_tp=int(base[:,0].sum()),base_fp=int(base[:,1].sum()),shard_sha=[digest(dict(identity=s['identity'],ids=s['ids'],done=s['done'],grid=s['grid'])) for s in shards])
