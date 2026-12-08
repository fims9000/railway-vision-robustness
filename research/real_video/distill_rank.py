"""M8: prospectively split development groups, GT-gated COCO teacher.
No original TEST/STRESS or sealed OSDaR23 frames, no previous adapted weights.
"""
import argparse, hashlib, json, os, time, zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss
from architecture_screen import FIT, TUNE, TEST, STRESS, GRID, TRAIN_SIZE, EVAL_SIZE, make_model, dense_diagnostic
from architecture_aggregate import counts, sum_counters
from joint_rank import forward_raw, aux_frame
from dense_rank import Correction, source_boxes, fp_types
from run_architecture_screen import source, inventory_for, fetch_batch
from run_tone_mrsi import make_input
from run_dual_head import direct_counts
from run_remaining_groups import LARGE_SHA
from run_motion import SHA
from run_support_shard import sha
from dual_infer import prepare, unpack
from support_shards import atomic, digest
from visual import iou

DEV=tuple(FIT)+tuple(TUNE)
# Every development group is held out exactly once. Within a fold, no group
# appears in multiple roles. Never load a model adapted on all DEV.
FOLDS=(
    (('F:7.8','F:7.12','M:20201120','M:20201224'),('F:7.13','M:20210305')),
    (('F:7.13','F:8.3','M:20210305','M:20201106'),('F:7.19','M:20210115')),
    (('F:7.19','F:7.24','M:20210115'),('F:7.8','M:20201120')),
)
MODES=('native','M6','M7','M8L','M8F','M8')
METHODS=('raw','larger',*MODES)
SEEDS=(42,43)
LIMIT=48
EPOCHS=4
KD_LOGIT=.25
KD_FEATURE=.5

def split(fold):
    ev,tu=FOLDS[fold]
    tr=tuple(g for g in DEV if g not in ev+tu)
    assert set(tr)|set(tu)|set(ev)==set(DEV)
    assert len(tr)+len(tu)+len(ev)==len(set(DEV))
    assert not set(DEV)&set(TEST+STRESS)
    for gs in (tr,tu,ev):
        assert {g.split(':')[0] for g in gs}=={'F','M'}
    return dict(fit=tr,tune=tu,evaluation=ev)

def balanced_batches(groups,seed,epoch):
    """One image per group in each update; all methods share this schedule.
    Short groups are repeated cyclically, not treated as independent images.
    """
    assert groups and all(len(v)>0 for v in groups.values())
    rng=np.random.default_rng(seed+1009*epoch)
    n=max(map(len,groups.values()))
    order={}
    for g,v in groups.items():
        q=[]
        while len(q)<n:q.extend(rng.permutation(len(v)).tolist())
        order[g]=q[:n]
    return [[groups[g][order[g][i]] for g in groups] for i in range(n)]

def frame_labels(p,gt,meta):
    a,valid=source_boxes(p,meta)
    sim=iou(gt[:,2:6],a).max(0,initial=0)
    y=np.full(len(a),-1,np.int8)
    y[valid&(sim>=.5)]=1
    y[valid&(sim<.1)]=0
    return torch.from_numpy(y)

def teacher_masks(t,y,scale_sizes,id):
    """Fixed label-consistent teacher anchors. Sample positives and negatives
    independently at each level, avoiding domination by easy background.
    """
    assert len(t)==len(y)==sum(scale_sizes)
    out=[]; start=0
    rng=np.random.default_rng(int(hashlib.sha256(id.encode()).hexdigest()[:16],16))
    for n in scale_sizes:
        p=t[start:start+n].sigmoid().cpu().numpy()
        a=y[start:start+n].cpu().numpy()
        pos=np.flatnonzero((a==1)&(p>=.25))
        neg=np.flatnonzero((a==0)&(p<=.01))
        pos=pos[np.argsort(-p[pos],kind='stable')[:64]]
        neg=rng.permutation(neg)[:64]
        out.append((torch.from_numpy(pos.astype(np.int64)),torch.from_numpy(neg.astype(np.int64))))
        start+=n
    return out

def bernoulli_kl(s,t,T=2.):
    """KL(teacher || student) for Bernoulli scores; detached teacher."""
    t=t.detach()/T; s=s/T; q=t.sigmoid()
    return T*T*(F.softplus(s)-q*s-F.softplus(t)+q*t)

def distill_terms(a,t,student_labels,teacher_labels,student_features,teacher_features,id):
    sizes=[len(v) for v in student_features]
    assert sizes==[len(v) for v in teacher_features]
    masks=teacher_masks(t,teacher_labels,sizes,id)
    logit=[]; feat=[]; start=0; audit=dict(kd_logit_pos=0,kd_logit_neg=0,kd_feature_pos=0,kd_feature_neg=0)
    for n,sf,tf,(pos,neg) in zip(sizes,student_features,teacher_features,masks):
        for name,label,ii in [('pos',1,pos),('neg',0,neg)]:
            if len(ii):
                # Feature tether uses fixed teacher masks (cannot evade by
                # moving a student's box). Logit KD only when GT labels agree.
                feat.append((sf[ii,:-2]-tf[ii,:-2].detach()).square().mean())
                audit['kd_feature_'+name]+=len(ii)
                jj=ii+start; jj=jj[student_labels[jj]==label]
                if len(jj):
                    logit.append(bernoulli_kl(a[jj],t[jj]).mean())
                    audit['kd_logit_'+name]+=len(jj)
        start+=n
    zero=a.sum()*0
    return (torch.stack(logit).mean() if logit else zero,
            torch.stack(feat).mean() if feat else zero,audit)

def make_student(base,kind,seed):
    assert kind in MODES
    m,_=make_model(base,'neck_head')
    # make_model itself seeds 42. Reseed explicitly before corrector init.
    torch.manual_seed(seed)
    c=None if kind=='native' else Correction('visual_rank').eval()
    return m,c

def grad_present(loss,params):
    if not loss.requires_grad:return False
    gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return any(g is not None and bool(torch.isfinite(g).all()) and bool((g!=0).any()) for g in gs)

def train_model(base,groups,kind,seed,epochs=EPOCHS,size=TRAIN_SIZE):
    model,corr=make_student(base,kind,seed); criterion=v8DetectionLoss(model)
    before={n:v.detach().clone() for n,v in model.state_dict().items()}
    cbefore={} if corr is None else {n:v.detach().clone() for n,v in corr.state_dict().items()}
    names={n for n,p in model.named_parameters() if p.requires_grad}
    params=[p for p in model.parameters() if p.requires_grad]
    neck=[p for mod in model.model[10:-1] for p in mod.parameters() if p.requires_grad]
    opt_groups=[dict(params=params,lr=1e-4)]
    if corr is not None:opt_groups.append(dict(params=list(corr.parameters()),lr=1e-3))
    opt=torch.optim.AdamW(opt_groups,weight_decay=1e-4)
    coeff_logit=KD_LOGIT if kind in ('M8L','M8') else 0.
    coeff_feature=KD_FEATURE if kind in ('M8F','M8') else 0.
    ranked=kind in ('M7','M8L','M8F','M8')
    loss_history=[]; steps=0; mining={}; grad=dict(rank_neck=False,rank_corrector=False,kd_logit_neck=False,kd_feature_neck=False)
    exposure={g:0 for g in groups}
    start=time.monotonic()
    for e in range(epochs):
        values=[]
        for rows in balanced_batches(groups,seed,e):
            for r in rows:exposure[r['group']]+=1
            X,_,meta,target=make_input(rows,size);opt.zero_grad(set_to_none=True)
            out,raw,p,z,a,sf=forward_raw(model,X,corr,return_features=True)
            native=criterion(raw,target)[0].sum()/len(rows)
            cls=rank=preserve=dl=df=native*0
            if corr is not None:
                with torch.no_grad():tp,_,_,tz,_,tf=forward_raw(base,X,return_features=True)
                aux=[]; kd=[]
                for j,r in enumerate(rows):
                    ty=frame_labels(tp[j],r['gt'],meta[j])
                    aux.append(aux_frame(p[j],z[j],a[j],r['gt'],meta[j],r['id'],dict(z=tz[j],label=ty)))
                    if coeff_logit or coeff_feature:
                        sy=frame_labels(p[j],r['gt'],meta[j])
                        kd.append(distill_terms(a[j],tz[j],sy,ty,[v[j] for v in sf],[v[j] for v in tf],r['id']))
                cls,rank,preserve=[torch.stack([v[k] for v in aux]).mean() for k in range(3)]
                for v in aux: mining=sum_counters((mining,v[3]))
                if kd:
                    dl,df=[torch.stack([v[k] for v in kd]).mean() for k in range(2)]
                    for v in kd:mining=sum_counters((mining,v[2]))
                if ranked and not grad['rank_neck']:grad['rank_neck']=grad_present(rank,neck)
                if ranked and not grad['rank_corrector']:grad['rank_corrector']=grad_present(rank,list(corr.parameters()))
                if coeff_logit and not grad['kd_logit_neck']:grad['kd_logit_neck']=grad_present(dl,neck)
                if coeff_feature and not grad['kd_feature_neck']:grad['kd_feature_neck']=grad_present(df,neck)
            total=native+.25*cls+(.25*rank if ranked else 0)+.05*preserve+coeff_logit*dl+coeff_feature*df
            assert bool(torch.isfinite(total)) and total.requires_grad
            total.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for g in opt_groups for p in g['params']],10.)
            assert bool(torch.isfinite(norm))
            opt.step();steps+=1
            values.append([float(v.detach()) for v in (total,native,cls,rank,preserve,dl,df)])
        loss_history.append(np.mean(values,axis=0).tolist())
        print('M8_TRAIN',kind,seed,e+1,steps,loss_history[-1],flush=True)
    state=model.state_dict()
    assert all(torch.equal(v,before[k]) for k,v in state.items() if k not in names)
    assert len(set(exposure.values()))==1
    delta=float(sum((state[k]-before[k]).square().sum() for k in names).sqrt())
    cdelta=0. if corr is None else float(sum((corr.state_dict()[k]-v).square().sum() for k,v in cbefore.items()).sqrt())
    assert delta>0 and (corr is None or cdelta>0)
    if ranked:assert grad['rank_neck'] and grad['rank_corrector'],('rank gradient absent',kind)
    if coeff_logit:assert grad['kd_logit_neck'],('logit KD gradient absent',kind)
    if coeff_feature:assert grad['kd_feature_neck'],('feature KD gradient absent',kind)
    return model.eval(),corr,dict(kind=kind,steps=steps,exposure=exposure,losses=loss_history,
        loss_columns=['total','native','bce','rank','preserve','logit_kd','feature_kd'],
        gradients=grad,mining=mining,detector_delta_l2=delta,corrector_delta_l2=cdelta,
        frozen_state_verified=True,seconds=time.monotonic()-start)

def acquire(gs,out,role,seconds):
    data={}; manifest={}
    for g in gs:
        assert g in DEV
        d,name,file,f=source(g,seconds)
        rec=dict(checksum=file['checksum'],selected=[],done={},identity=[],frames=0,gt=0)
        data[g]=[];manifest[g]=rec
        try:
            with zipfile.ZipFile(f) as z:
                info,chosen=inventory_for(z,d,name,LIMIT);rec['selected']=[id for id,_ in chosen]
                for i in range(0,len(chosen),4):
                    rows,bad=fetch_batch(z,f,info,chosen[i:i+4],d);rec['done'].update(bad)
                    for r in rows:
                        r['group']=g
                        rec['done'][r['id']]='scored';rec['frames']+=1;rec['gt']+=len(r['gt'])
                        rec['identity'].append(dict(id=r['id'],image_sha=hashlib.sha256(r['im'].tobytes()).hexdigest(),
                            shape=list(r['im'].shape),label_sha=hashlib.sha256(r['gt'].tobytes()).hexdigest()))
                        data[g].append(r)
                    atomic(out/(role+'_manifest.json'),manifest)
                    print('M8_ACQUIRE',role,g,len(rec['done']),len(chosen),flush=True)
            assert len(rec['done'])==len(rec['selected']) and rec['frames']>0
        finally:f.session.close()
    assert all(sum(v['gt'] for g,v in manifest.items() if g.startswith(d+':'))>0 for d in ('F','M'))
    return data,manifest

@torch.no_grad()
def evaluate(models,groups,policy=None):
    results={}
    for g,rows in groups.items():
        grid={m:np.zeros((len(GRID),2),int) for m in METHODS}; fixed={}; diagnostics={}; elapsed={}
        for i in range(0,len(rows),4):
            batch=rows[i:i+4];X,meta=prepare([r['im'] for r in batch],EVAL_SIZE)
            for m,(net,c) in models.items():
                t0=time.monotonic()
                # v8s has different feature channel sizes; only v8n corrected.
                if m in ('raw','larger','native'):pred=net(X)[0]
                else:pred=forward_raw(net,X,c)[0]
                b=unpack(pred,meta,EVAL_SIZE)
                elapsed[m]=elapsed.get(m,0.)+time.monotonic()-t0
                for j,r in enumerate(batch):
                    gt=r['gt'];q=b[j]
                    grid[m]+=np.asarray([direct_counts(gt,q[q[:,4]>=t]) for t in GRID],int)
                    if m!='larger':
                        diagnostics[m]=sum_counters((diagnostics.get(m,{}),dense_diagnostic(pred[j],gt,q,meta[j],EVAL_SIZE)))
                    options={}
                    if m in ('raw','larger'):options[m+'25']=.25
                    if policy is not None:
                        options[m]=policy['methods'][m]['threshold']
                        options[m+'_pooled']=policy['methods'][m]['pooled_threshold']
                    for name,t in options.items():
                        v=q[q[:,4]>=t]
                        fixed[name]=sum_counters((fixed.get(name,{}),dict(fp_types(gt,v),gt=len(gt),frames=1)))
        if policy is not None:fixed['selected']=fixed[policy['selected']].copy()
        results[g]=dict(frames=len(rows),gt=sum(len(r['gt']) for r in rows),grid={m:v.tolist() for m,v in grid.items()},fixed=fixed,diagnostics=diagnostics,timing=elapsed)
        print('M8_EVAL',g,len(rows),results[g]['gt'],flush=True)
    return results

def calibrate(rows):
    groups=tuple(rows)
    base=np.array([[rows[g]['fixed']['raw25'][k] for k in ('tp','fp')] for g in groups])
    methods={}
    for m in METHODS:
        a=np.array([rows[g]['grid'][m] for g in groups]); total=a.sum(0)
        fp_ok=(a[:,:,1]<=base[:,1,None]).all(0)
        keep=fp_ok&(a[:,:,0]>=base[:,0,None]).all(0)
        feasible=np.flatnonzero(keep);fallback=np.flatnonzero(fp_ok)
        order=lambda k:(total[k,0],-total[k,1],GRID[k])
        j=max(feasible if len(feasible) else fallback,key=order)
        k=max(np.flatnonzero(total[:,1]<=base[:,1].sum()),key=order)
        eligible=bool(keep[j] and (total[j,0]>base[:,0].sum() or total[j,1]<base[:,1].sum()))
        methods[m]=dict(threshold=GRID[j],tp=int(total[j,0]),fp=int(total[j,1]),eligible=eligible,
            pooled_threshold=GRID[k],pooled_tp=int(total[k,0]),pooled_fp=int(total[k,1]),
            per_group=[dict(group=g,tp=int(a[i,j,0]),fp=int(a[i,j,1]),base_tp=int(base[i,0]),base_fp=int(base[i,1])) for i,g in enumerate(groups)])
    eligible=[m for m in METHODS if methods[m]['eligible']]
    selected=max(eligible,key=lambda m:(methods[m]['tp'],-methods[m]['fp'],-METHODS.index(m))) if eligible else 'raw25'
    return dict(groups=list(groups),selected=selected,methods=methods,grid=list(GRID),tune_sha=digest(rows))

def verify_fixed(rows,cal):
    for g,v in rows.items():
        for m,q in cal['methods'].items():
            for suf,k in [('', 'threshold'),('_pooled','pooled_threshold')]:
                c=v['fixed'][m+suf]
                assert [c['tp'],c['fp']]==v['grid'][m][GRID.index(q[k])],(g,m,suf)
                assert c['tp']+c['fn']==v['gt'] and c['fp']==c['duplicate']+c['localization']+c['background']
        assert v['fixed']['selected']==v['fixed'][cal['selected']]

def main():
    p=argparse.ArgumentParser();p.add_argument('--fold',type=int,choices=range(3),required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--seconds',type=int,default=2000)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(a.seed)
    out=a.output;out.mkdir(parents=True,exist_ok=True);(out/'weights').mkdir(exist_ok=True)
    roles=split(a.fold);assert sha(a.weights)==SHA
    base=YOLO(str(a.weights)).model.float().eval()
    for par in base.parameters():par.requires_grad_(False)
    before={k:v.detach().clone() for k,v in base.state_dict().items()}
    fit,fit_manifest=acquire(roles['fit'],out,'fit',a.seconds)
    state=dict(status='INCOMPLETE',fold=a.fold,seed=a.seed,roles=roles,fit_manifest=fit_manifest,base_sha=SHA,commit=os.environ.get('GITHUB_SHA','local'),models={})
    atomic(out/'fit_state.json',state)
    X,_=prepare([next(iter(fit.values()))[0]['im']],128)
    models={'raw':(base,None)}
    large=YOLO('yolov8s.pt').model.float().eval();assert sha('yolov8s.pt')==LARGE_SHA
    models['larger']=(large,None)
    for m in MODES:
        net,c,info=train_model(base,fit,m,a.seed)
        w=out/'weights'/(m+'.pt')
        torch.save(dict(model=net.state_dict(),correction=c.state_dict() if c is not None else None),w)
        reopened,rc=make_student(base,m,a.seed);payload=torch.load(w,map_location='cpu',weights_only=True)
        reopened.load_state_dict(payload['model'],strict=True)
        if rc is not None:rc.load_state_dict(payload['correction'],strict=True)
        with torch.no_grad():
            pred,raw,*_=forward_raw(net,X,c);pred2,raw2,*_=forward_raw(reopened,X,rc)
            torch.testing.assert_close(pred,pred2,rtol=0,atol=0)
            for u,v in zip(raw,raw2):torch.testing.assert_close(u,v,rtol=0,atol=0)
            torch.testing.assert_close(pred,net.model[-1]._inference(raw),rtol=1e-6,atol=1e-7)
        state['models'][m]=dict(info,sha256=sha(w),reopen_verified=True)
        atomic(out/'fit_state.json',state)
        models[m]=(reopened.eval(),rc)
        del net,c,payload
    assert len({v['steps'] for v in state['models'].values()})==1
    assert all(torch.equal(v,before[k]) for k,v in base.state_dict().items())
    state['status']='COMPLETE';atomic(out/'fit_state.json',state)
    del fit
    tune,tune_manifest=acquire(roles['tune'],out,'tune',a.seconds)
    tune_metrics=evaluate(models,tune);del tune
    cal=calibrate(tune_metrics)
    atomic(out/'calibration.json',cal);atomic(out/'tune_metrics.json',tune_metrics)
    print('M8_CALIBRATION',a.fold,a.seed,cal['selected'],flush=True)
    # No training/calibration after evaluation acquisition.
    ev,ev_manifest=acquire(roles['evaluation'],out,'evaluation',a.seconds)
    ids=[id for manifest in (fit_manifest,tune_manifest,ev_manifest) for v in manifest.values() for id in v['selected']]
    assert len(ids)==len(set(ids))
    metrics=evaluate(models,ev,cal);verify_fixed(metrics,cal)
    result=dict(status='COMPLETE',fold=a.fold,seed=a.seed,roles=roles,fit_sha=digest(state),calibration_sha=digest(cal),
        manifests=dict(fit=fit_manifest,tune=tune_manifest,evaluation=ev_manifest),calibration=cal,evaluation=metrics,
        scope='Development-only grouped CV on previously used fit/tune groups; no independent source or old TEST/IR access.')
    atomic(out/'result.json',result)
    print('M8_COMPLETE',a.fold,a.seed,[(g,v['frames'],v['gt']) for g,v in metrics.items()],flush=True)

if __name__=='__main__':main()
