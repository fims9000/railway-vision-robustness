"""Joint detector and pre-NMS rank correction; locked paired ablations."""
import copy,time
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8DetectionLoss
from architecture_screen import GRID,FIT,TUNE,TEST,STRESS,TRAIN_SIZE,EVAL_SIZE,BATCH,EPOCHS,make_model,dense_diagnostic
from run_tone_mrsi import make_input
from dense_rank import Correction,CHANNELS,GAMMA,SOURCE_TRAINING_SHA,source_boxes,mining,fp_types,capture
from run_dual_head import direct_counts
from visual import iou
from dual_head import unpack,single_forward,shared_forward,accept
from support_shards import digest

TRAINED=('M2b','M4','M5','M6','M7')
METHODS=('raw','larger','native_head','native_neck','M3','M3score',*TRAINED)
JOINT=('M2b','M6','M7')
RANKED=('M5','M7')
DENSE_COMMIT='8addfcf9039f0a35f44274ba0527023198ba6e60'

def forward_raw(model,X,correction=None,return_features=False):
    """No detach/no no_grad here: gradients reach actual Neck and Head.
    Use native raw DFL/class tensors; correct only person channel before
    task-aligned assignment, loss and final NMS. Keep BN in eval mode.
    """
    saved=[]
    def hook(m,args):saved.append(tuple(args[0]))
    h=model.model[-1].register_forward_pre_hook(hook)
    try:p,raw=model(X)
    finally:h.remove()
    assert len(saved)==1 and tuple(v.shape[1] for v in saved[0])==CHANNELS
    f=[];z=[];new=[];corrected=[]
    for l,(a,b) in enumerate(zip(saved[0],raw)):
        assert a.shape[2:]==b.shape[2:] and b.shape[1]==144
        c=b[:,64:].flatten(2).transpose(1,2).contiguous()
        v=a.flatten(2).transpose(1,2).contiguous()
        v=(v/v.square().mean(-1,keepdim=True).add(1e-6).sqrt()).clamp(-5,5)
        person=c[...,0]
        scores=torch.stack((person,c[...,1:].amax(-1)),-1).div(8).clamp(-2,2)
        feat=torch.cat((v,scores),-1)
        f.append(feat);z.append(person)
        q=person if correction is None else person+correction.residual(l,feat)
        corrected.append(q)
        new.append(torch.cat((b[:,:64],q.reshape(b.shape[0],1,*b.shape[2:]),b[:,65:]),1))
    original=torch.cat(z,1)
    final=torch.cat(corrected,1)
    # Exact same decoded geometry and non-person probabilities in this
    # forward pass. Across jointly trained models these may change.
    out=torch.cat((p[:,:4],final.sigmoid().unsqueeze(1),p[:,5:]),1)
    return (out,new,p,original,final,f) if return_features else (out,new,p,original,final)

def make_joint(adapted,kind):
    assert kind in TRAINED
    torch.manual_seed(42)
    model,_=make_model(adapted,'neck_head')
    if kind not in JOINT:
        for p in model.parameters():p.requires_grad_(False)
    corr=None if kind=='M2b' else Correction('visual_rank').eval()
    model.eval()
    return model,corr

@torch.no_grad()
def teacher_rows(model,fit,size,batch):
    rows={}
    for i in range(0,len(fit),batch):
        b=fit[i:i+batch];X,_,meta,_=make_input(b,size)
        p,_,_,z,_=forward_raw(model,X)
        for j,r in enumerate(b):
            a,valid=source_boxes(p[j],meta[j]);sim=iou(r['gt'][:,2:6],a).max(0,initial=0)
            label=np.full(len(a),-1,np.int8);label[valid&(sim>=.5)]=1;label[valid&(sim<.1)]=0
            assert r['id'] not in rows
            rows[r['id']]=dict(z=z[j].detach().clone(),label=torch.from_numpy(label))
    assert len(rows)==len(fit)
    return rows

def rank_loss(a,z,y):
    # Rank weak positives above the highest scoring mined negatives.
    # Selection is discrete and uses detached uncorrected scores.
    pos=torch.where((y>0)&(z.detach().sigmoid()<.25))[0]
    neg=torch.where(y<=0)[0]
    pos=pos[torch.argsort(z.detach()[pos],stable=True)[:16]]
    neg=neg[torch.argsort(z.detach()[neg],descending=True,stable=True)[:32]]
    if not len(pos) or not len(neg):return a.sum()*0,0
    return F.softplus(1-a[pos,None]+a[None,neg]).mean(),len(pos)*len(neg)

def aux_frame(p,z,a,gt,meta,id,teacher):
    m=mining(p.detach(),gt,meta,id)
    ids=torch.from_numpy(m['indices'][m['hard']]).long()
    y=torch.from_numpy(m['y'][m['hard']]).float()
    v=a[ids];r=z[ids]
    pos=y>0;neg=~pos
    bce=F.binary_cross_entropy_with_logits(v,y,reduction='none')
    cls=torch.stack([bce[k].mean() for k in (pos,neg) if bool(k.any())]).mean()
    rank,pairs=rank_loss(v,r,y)
    t=teacher['z'][ids];label=teacher['label'][ids]
    same=(label==y)
    easy=same&((pos&(t.sigmoid()>=.5))|(neg&(t.sigmoid()<=.001)))
    # Fixed initial adapted teacher, not current z: prevents drift in
    # already correct scores when neck/head are being updated.
    preserve=(v[easy]-t[easy]).square().mean() if bool(easy.any()) else v.sum()*0
    return cls,rank,preserve,dict(positive=int(pos.sum()),negative=int(neg.sum()),weak_positive=int((pos&(r.detach().sigmoid()<.25)).sum()),
        strong_negative=int((neg&(r.detach().sigmoid()>=.25)).sum()),preserved=int(easy.sum()),pairs=pairs,gt=m['gt'],gt_with_positive=m['gt_with_positive'])

def train_joint(adapted,kind,fit,teacher,epochs=EPOCHS,size=TRAIN_SIZE,batch=BATCH):
    model,corr=make_joint(adapted,kind)
    model.args=SimpleNamespace(**DEFAULT_CFG_DICT)
    criterion=v8DetectionLoss(model)
    before={n:v.detach().clone() for n,v in model.state_dict().items()}
    cbefore={} if corr is None else {n:v.detach().clone() for n,v in corr.state_dict().items()}
    groups=[]
    params=[p for p in model.parameters() if p.requires_grad]
    if params:groups.append(dict(params=params,lr=1e-4))
    if corr is not None:groups.append(dict(params=list(corr.parameters()),lr=1e-3))
    opt=torch.optim.AdamW(groups,weight_decay=1e-4)
    start=time.monotonic();losses=[];steps=0;counts={}
    rank_neck_grad_verified=False;rank_corr_grad_verified=False
    names={n for n,p in model.named_parameters() if p.requires_grad}
    neck_parameters=[p for mod in model.model[10:-1] for p in mod.parameters() if p.requires_grad]
    for e in range(epochs):
        order=np.random.default_rng(42+e).permutation(len(fit));vv=[]
        for i in range(0,len(order),batch):
            rows=[fit[j] for j in order[i:i+batch]]
            X,_,meta,target=make_input(rows,size);opt.zero_grad(set_to_none=True)
            out,raw,p,z,a=forward_raw(model,X,corr)
            native,_=criterion(raw,target)
            native=native.sum()/len(rows)
            cls=rank=preserve=native*0
            if corr is not None:
                aux=[aux_frame(p[j],z[j],a[j],r['gt'],meta[j],r['id'],teacher[r['id']]) for j,r in enumerate(rows)]
                cls,rank,preserve=[torch.stack([v[k] for v in aux]).mean() for k in range(3)]
                for _,_,_,ct in aux:
                    for k,v in ct.items():counts[k]=counts.get(k,0)+v
                if kind in RANKED and sum(v[3]['pairs'] for v in aux)>0:
                    if kind=='M7' and not rank_neck_grad_verified:
                        gs=torch.autograd.grad(rank,neck_parameters,retain_graph=True,allow_unused=True)
                        rank_neck_grad_verified=any(g is not None and bool(torch.isfinite(g).all()) and bool((g!=0).any()) for g in gs)
                    if not rank_corr_grad_verified:
                        gs=torch.autograd.grad(rank,list(corr.parameters()),retain_graph=True,allow_unused=True)
                        rank_corr_grad_verified=any(g is not None and bool(torch.isfinite(g).all()) and bool((g!=0).any()) for g in gs)
            loss=native+.25*cls+(.25*rank if kind in RANKED else 0)+.05*preserve
            assert torch.isfinite(loss) and loss.requires_grad
            loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']],10.)
            assert torch.isfinite(norm)
            opt.step();steps+=1
            vv.append([float(v.detach()) for v in (loss,native,cls,rank,preserve)])
        losses.append(np.mean(vv,axis=0).tolist());print('JOINT_TRAIN',kind,e+1,losses[-1],flush=True)
    state=model.state_dict()
    assert all(torch.equal(state[k],before[k]) for k in before if k not in names),'frozen state changed'
    delta=float(sum((state[k]-before[k]).square().sum() for k in names).sqrt()) if names else 0.
    cd=float(sum((corr.state_dict()[k]-v).square().sum() for k,v in cbefore.items()).sqrt()) if corr is not None else 0.
    assert (delta>0)==(kind in JOINT) and (cd>0)==(corr is not None)
    if kind in RANKED:assert rank_corr_grad_verified,'no ranking gradient to corrector on real training data'
    if kind=='M7':assert rank_neck_grad_verified,'no ranking gradient to neck on real training data'
    return model.eval(),corr,dict(kind=kind,steps=steps,losses=losses,loss_columns=['total','native','sampled_bce','rank','preserve'],
        trainable_detector=sum(p.numel() for p in model.parameters() if p.requires_grad),
        trainable_corrector=sum(p.numel() for p in corr.parameters()) if corr is not None else 0,
        detector_delta_l2=delta,corrector_delta_l2=cd,frozen_state_verified=True,
        rank_neck_grad_verified=rank_neck_grad_verified,rank_corrector_grad_verified=rank_corr_grad_verified,
        mining_audit=counts,seconds=time.monotonic()-start)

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
