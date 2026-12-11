"""Train joint native graph models on the exact completed V2 source split.

Cache frozen backbone tensors locally; no feature/image cache in artifacts.
Use previously locked Freight calibration only after separate validation.
"""
import argparse,json,time,shutil,hashlib
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from phase import letterbox
from temporal_features_fuzzy import flow_gray,optical
from temporal_refinement_v2 import validation_key
import run_temporal_refinement_v2 as v2source
import run_temporal_refinement as old
import run_scene_graph_tnorm as source
from integrated_temporal_neck import *
from support_shards import atomic,digest
from run_support_shard import sha
from run_remaining_groups import LARGE_SHA

EPOCHS=4
BATCH=4
CHECKPOINTS=(2,4)
METHODS=('raw',*(m for m in MODES))

def base_model(weights):
    torch.set_num_threads(2);cv2.setNumThreads(2)
    assert sha(weights)==LARGE_SHA
    model=YOLO(str(weights)).model.float().eval()
    for p in model.parameters():p.requires_grad_(False)
    return model

def frame(model,im,size):
    canvas,meta=letterbox(im,size)
    X=torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1)[None].float()/255.
    features=backbone(model,X)
    gray,mask=flow_gray(canvas,meta,dim=384 if size==TRAIN_SIZE else 896)
    return features,meta,gray,mask

def same_context(previous,index,meta):
    return previous is not None and index==previous['index']+1 and tuple(meta)==tuple(previous['meta'])

class Cache:
    def __init__(self,base,root):
        self.base=base;self.root=root;self.previous=None;self.bytes=0
        self.root.mkdir(parents=True,exist_ok=False)
        assert shutil.disk_usage(root).free>7*1024**3, 'insufficient cache disk'
    def reset(self):self.previous=None
    @torch.no_grad()
    def infer(self,image,index,identity,gt=None):
        fs,meta,gray,mask=frame(self.base,image,TRAIN_SIZE)
        prev=self.previous if same_context(self.previous,index,meta) else None
        align=optical(gray,prev['gray'],mask,prev['mask']) if prev is not None else None
        key=identity['id'];path=self.root/(key+'.pt');assert not path.exists()
        # Save at feature-level resolution later via interpolation; compressed
        # fp16 features only in temporary disk cache, float32 for model.
        obj=dict(features=[v.half() for v in fs],
                 alignment=[v.half() for v in align] if align is not None else None,
                 gt=torch.from_numpy(np.asarray(gt,float)),meta=list(meta))
        torch.save(obj,path);self.bytes+=path.stat().st_size
        r=dict(index=index,id=key,identity=identity,path=path,
               previous=prev['path'] if prev else None,meta=meta)
        self.previous=dict(index=index,meta=meta,gray=gray,mask=mask,path=path)
        return r

def build_cache(base,a,prior):
    cache=Cache(base,a.cache)
    root=old.mot_sources(a.root);fit={g:[] for g in v2source.FIT};valid={g:[] for g in (v2source.VALID_MOT,)+v2source.VALID_RAIL}
    for g in v2source.FIT_MOT:
        cache.reset()
        for rr in v2source.mot_clips(cache,root,g,96):fit[g].extend(rr)
    cache.reset()
    for rr in v2source.mot_clips(cache,root,v2source.VALID_MOT,48):valid[v2source.VALID_MOT].extend(rr)
    cache.reset()
    for g,rr in v2source.rail_clips(cache,a.prior,a.plan):
        (fit if g in fit else valid)[g].extend(rr)
    man=lambda d:{g:[r['identity'] for r in rr] for g,rr in d.items()}
    assert man(fit)==prior['fit_manifest'] and man(valid)==prior['val_manifest']
    all_rows=[r for rr in [*fit.values(),*valid.values()] for r in rr]
    assert len(all_rows)==1126 and len({r['id'] for r in all_rows})==1126
    # Previous references can never cross selected clips or source groups.
    for rr in [*fit.values(),*valid.values()]:
        paths={r['path'] for r in rr}
        assert all(r['previous'] is None or r['previous'] in paths for r in rr)
    atomic(a.output/'cache_receipt.json',dict(status='COMPLETE',fit_manifest_sha=prior['fit_manifest_sha'],
        val_manifest_sha=prior['val_manifest_sha'],fit_frames=946,val_frames=180,bytes=cache.bytes,
        fit_context=sum(r['previous'] is not None for rr in fit.values() for r in rr),
        val_context=sum(r['previous'] is not None for rr in valid.values() for r in rr)))
    return fit,valid

def load(r,context):
    a=torch.load(r['path'],weights_only=True,map_location='cpu')
    fs=[v.float() for v in a['features']]
    if context and r['previous'] is not None:
        prev=torch.load(r['previous'],weights_only=True,map_location='cpu')
        assert a['alignment'] is not None
        return fs,[v.float() for v in prev['features']],[v.float() for v in a['alignment']],a['gt'].numpy(),tuple(a['meta'])
    return fs,None,None,a['gt'].numpy(),tuple(a['meta'])

@torch.no_grad()
def validate(base,model,mode,groups):
    out={}
    for g,rows in groups.items():
        total={'raw':Counter(),'head':Counter()}
        for r in rows:
            fs,p,al,gt,meta=load(r,mode in ('attention','product'))
            x,_=native_raw(base,fs,None,None,'native')
            y,_=native_raw(model,fs,p,al,mode)
            for k,raw,net in [('raw',x,base),('head',y,model)]:
                pred=unpack(decoded(net,raw),[meta],TRAIN_SIZE)[0]
                z,_=old.metric(gt,pred[pred[:,4]>=.4],meta,False)
                total[k].update(z)
        out[g]=total
    return out

def train(base,fit,valid,mode,seed,output):
    model=make_model(base,mode,seed);loss=criterion(model)
    before={n:v.detach().clone() for n,v in model.state_dict().items()}
    names={n for n,p in model.named_parameters() if p.requires_grad}
    params=[p for n,p in model.named_parameters() if n in names and not n.startswith('temporal_gate.')]
    gates=[p for n,p in model.named_parameters() if n.startswith('temporal_gate.')]
    opt=torch.optim.AdamW([dict(params=params,lr=5e-5)]+([dict(params=gates,lr=3e-4)] if gates else []),weight_decay=1e-4)
    rows=[(g,r) for g,rr in fit.items() for r in rr];assert len(rows)==946
    history=[];best=None;steps=0;gate_grad=False;neck_grad=False;head_grad=False
    for ep in range(1,EPOCHS+1):
        rng=np.random.default_rng(seed+1009*ep);order=rng.permutation(len(rows));sums=np.zeros(4);visits=Counter()
        for j in range(0,len(order),BATCH):
            batch=order[j:j+BATCH];opt.zero_grad(set_to_none=True)
            for idx in batch:
                g,r=rows[idx];visits[g]+=1
                use=rng.random()>=.2
                fs,prev,al,gt,meta=load(r,use and mode in ('attention','product'))
                raw,ws=native_raw(model,fs,prev,al,mode)
                v,parts=objective(loss,raw,gt,meta,TRAIN_SIZE)
                (v/len(batch)).backward()
                sums[0]+=float(v.detach());sums[1:]+=np.asarray(parts.cpu()).reshape(3)
            for name,p in model.named_parameters():
                good=p.grad is not None and bool((p.grad!=0).any())
                if name.startswith('temporal_gate.') and good:gate_grad=True
                if name.startswith('model.') and good:
                    k=int(name.split('.')[1]);neck_grad|=10<=k<22;head_grad|=k==22
            norm=torch.nn.utils.clip_grad_norm_(params+gates,5.);assert bool(torch.isfinite(norm))
            opt.step();steps+=1
            if steps%100==0:print('V3_STEP',mode,seed,ep,steps,float(sums[0]/max(1,sum(visits.values()))),flush=True)
        assert dict(visits)=={g:len(v) for g,v in fit.items()}
        rec=dict(epoch=ep,steps=steps,visits=dict(visits),losses=(sums/946).tolist())
        if ep in CHECKPOINTS:
            v=validate(base,model,mode,valid);key=validation_key(v,ep);rec.update(validation=v,key=list(key))
            if best is None or key<best[0]:
                best=(key,ep,{n:v.detach().cpu().clone() for n,v in model.state_dict().items() if n in names})
        history.append(rec);print('V3_EPOCH',mode,seed,ep,steps,json.dumps(rec),flush=True)
    state=model.state_dict()
    assert best is not None and neck_grad and head_grad and (mode=='native' or gate_grad)
    assert all(torch.equal(v,before[n]) for n,v in state.items() if n not in names)
    assert any(not torch.equal(best[2][n],before[n]) for n in names if n.startswith('model.22.'))
    assert any(not torch.equal(best[2][n],before[n]) for n in names if n.startswith('model.') and 10<=int(n.split('.')[1])<22)
    if gates:assert any(not torch.equal(best[2][n],before[n]) for n in names if n.startswith('temporal_gate.'))
    path=output/(mode+'.pt');torch.save(best[2],path)
    state.update(best[2]);model.load_state_dict(state,strict=True)
    reopened=restore(base,mode,seed,path)
    probe=rows[0][1];fs,p,al,*_=load(probe,True)
    with torch.no_grad():
        x,_=native_raw(model,fs,p,al,mode);y,_=native_raw(reopened,fs,p,al,mode)
        assert all(torch.equal(a,b) for a,b in zip(x,y))
    return dict(mode=mode,seed=seed,steps=steps,selected_epoch=best[1],history=history,
        trainable=sum(p.numel() for p in params+gates),frozen_verified=True,
        neck_gradient=neck_grad,head_gradient=head_grad,gate_gradient=gate_grad,
        reopen_verified=True,sha256=sha(path))

def restore(base,mode,seed,path):
    m=make_model(base,mode,seed);state=m.state_dict()
    data=torch.load(path,weights_only=True,map_location='cpu')
    assert set(data)=={n for n,p in m.named_parameters() if p.requires_grad}
    state.update(data);m.load_state_dict(state,strict=True)
    return m.eval()

def fit(a):
    base=base_model(a.weights);prior=json.loads(a.v2_receipt.read_text())
    assert prior['version']==2 and prior['status']=='COMPLETE'
    assert prior['fit_manifest_sha']==digest(prior['fit_manifest'])
    assert prior['val_manifest_sha']==digest(prior['val_manifest'])
    assert prior['rail_plan_sha']==digest(json.loads(a.plan.read_text()))
    a.output.mkdir(parents=True,exist_ok=True)
    receipt=dict(status='INCOMPLETE',version=3,seed=a.seed,weights_sha=LARGE_SHA,
        fit_manifest_sha=prior['fit_manifest_sha'],val_manifest_sha=prior['val_manifest_sha'],
        train_size=TRAIN_SIZE,eval_size=EVAL_SIZE,models={})
    atomic(a.output/'receipt.json',receipt)
    before={n:v.detach().clone() for n,v in base.state_dict().items()}
    try:
        fit_rows,val_rows=build_cache(base,a,prior)
        for mode in MODES:
            receipt['models'][mode]=train(base,fit_rows,val_rows,mode,a.seed,a.output)
            atomic(a.output/'receipt.json',receipt)
        assert len({v['steps'] for v in receipt['models'].values()})==1
        assert all(torch.equal(v,before[n]) for n,v in base.state_dict().items())
        receipt.update(status='COMPLETE',frozen_verified=True)
        atomic(a.output/'receipt.json',receipt);print('V3_TRAIN_COMPLETE',a.seed,flush=True)
    finally:
        if a.cache.exists():shutil.rmtree(a.cache)

class Detector:
    def __init__(self,base,models):
        self.base=base;self.models=models
    @torch.no_grad()
    def score(self,records,name,has_ids,ref=None):
        curves={k:[Counter() for _ in GRID] for k in ('raw',*self.models)}
        ids=[];previous=None;timing=Counter();contexts=0;gate_sum=Counter();gate_cells=Counter()
        for idx,im,gt,ident in records:
            t=time.monotonic();fs,meta,gray,mask=frame(self.base,im,EVAL_SIZE)
            timing['backbone']+=time.monotonic()-t
            p=previous if same_context(previous,idx,meta) else None
            t=time.monotonic();al=optical(gray,p['gray'],mask,p['mask']) if p else None
            timing['alignment']+=time.monotonic()-t;contexts+=int(p is not None)
            for k,m in [('raw',self.base),*self.models.items()]:
                mode=k.split('_')[0] if k!='raw' else 'native'
                t=time.monotonic()
                raw,gates=native_raw(m,fs,p['features'] if p else None,al,mode)
                pred=unpack(decoded(m,raw),[meta],EVAL_SIZE)[0]
                timing[k]+=time.monotonic()-t
                gate_sum[k]+=sum(float(w.sum()) for w in gates);gate_cells[k]+=sum(w.numel() for w in gates)
                for j,th in enumerate(GRID):
                    q,_=old.metric(gt,pred[pred[:,4]>=th],meta,False);curves[k][j].update(q)
            ids.append(ident);previous=dict(index=idx,meta=meta,gray=gray,mask=mask,features=fs)
        if ref is not None:
            assert ids==ref['identity']
            # Raw forward is the unchanged YOLO graph. All original thresholds
            # and counts must reproduce the previously locked baseline.
            for x,y in zip(curves['raw'],ref['curves']['raw']):
                assert dict(x)=={k:y[k] for k in x},('raw replay differs',x,y)
        return dict(clip=name,frames=len(ids),identity=ids,identity_sha=digest(ids),curves=curves,
            diagnostics=dict(contexts=contexts,gate_sum=gate_sum,gate_cells=gate_cells),
            timing=dict(timing),raw_replay_exact=ref is not None)

def evaluate(a):
    base=base_model(a.weights);models={};receipts={}
    for seed in SEEDS:
        path=a.models/('v3-fit-'+str(seed));r=json.loads((path/'receipt.json').read_text())
        assert r['status']=='COMPLETE' and r['seed']==seed and r['frozen_verified'] and r['weights_sha']==LARGE_SHA
        assert set(r['models'])==set(MODES)
        receipts[str(seed)]=digest(r)
        for mode in MODES:
            w=path/(mode+'.pt');assert sha(w)==r['models'][mode]['sha256']
            models[f'{mode}_{seed}']=restore(base,mode,seed,w)
    det=Detector(base,models)
    out=dict(status='INCOMPLETE',dataset='freight',group=a.group,weights_sha=LARGE_SHA,
        grid=GRID,receipts=receipts,clips=[])
    save=source.score_clip;source.score_clip=lambda d,rr,name,has_ids,ref=None:det.score(rr,name,has_ids,ref)
    try:source.freight(a,det,out)
    finally:source.score_clip=save
    out['status']='COMPLETE';atomic(a.output,out)
    print('V3_SCORE_COMPLETE',a.group,sum(c['frames'] for c in out['clips']),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('fit');q.add_argument('--seed',type=int,choices=SEEDS,required=True)
    for k in ('weights','root','output','cache','prior','plan','v2-receipt'):q.add_argument('--'+k,type=Path,required=True)
    q=sub.add_parser('evaluate');q.add_argument('--dataset',choices=('freight',),default='freight');q.add_argument('--group',choices=source.TUNE,required=True)
    for k in ('weights','models','root','output','reference','plan'):q.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.command=='fit':fit(a)
    else:evaluate(a)
if __name__=='__main__':main()
