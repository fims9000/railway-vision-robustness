"""Train an identity-initialized P2->P3 detail injection inside YOLOv8s.

Frozen pretrained backbone and neck. Matched native-head and pooled-detail
controls. No score postprocessing, no final independent data, no raw export.
"""
import argparse,copy,hashlib,json,shutil,time,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8DetectionLoss

MODES=('native_head','pooled_detail','phase_detail')
METHODS=('raw',*MODES)
TRAIN_SIZE=1024
EVAL_SIZE=1792
EPOCHS=4
RANK=32
GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)
SEEDS=(42,43)
LR=1e-4
MICRO=2

class DetailInjection(nn.Module):
    """Residual P3 feature update from stride-4 phases and native P3.
    Pooled ablation has identical tensors/parameters except phase information.
    Zero output projection makes initialization exactly identity.
    """
    def __init__(self,c2,c3,mode,rank=RANK):
        super().__init__()
        assert mode in ('pooled_detail','phase_detail')
        self.mode=mode
        self.detail=nn.Conv2d(4*c2,rank,1,bias=False)
        self.context=nn.Conv2d(c3,rank,1,bias=False)
        self.local=nn.Conv2d(rank,rank,3,padding=1,groups=rank,bias=False)
        self.out=nn.Conv2d(rank,c3,1,bias=False)
        nn.init.zeros_(self.out.weight)
    def phases(self,p2):
        if self.mode=='phase_detail':return F.pixel_unshuffle(p2,2)
        p=F.avg_pool2d(p2,2,2)
        return p.repeat_interleave(4,dim=1)
    def forward(self,p2,p3):
        q=self.phases(p2)
        assert q.shape[-2:]==p3.shape[-2:]
        return p3+self.out(F.silu(self.local(F.silu(self.detail(q)+self.context(p3)))))

def extract(base,x):
    """Execute the unchanged Ultralytics graph before Detect.
    Capture actual stride-4 backbone output and native final P3/P4/P5.
    """
    assert len(base.model)==23 and list(base.model[-1].f)==[15,18,21]
    ys=[]
    for m in base.model[:-1]:
        assert m.i==len(ys)
        if m.f!=-1:x=ys[m.f] if isinstance(m.f,int) else [x if j==-1 else ys[j] for j in m.f]
        x=m(x)
        ys.append(x if m.i in base.save or m.i==2 else None)
    a=[ys[2],*(ys[i] for i in base.model[-1].f)]
    assert all(v is not None and v.ndim==4 for v in a)
    assert a[0].shape[-2:]==tuple(2*s for s in a[1].shape[-2:])
    assert a[1].shape[-2:]==tuple(2*s for s in a[2].shape[-2:])
    assert a[2].shape[-2:]==tuple(2*s for s in a[3].shape[-2:])
    return a

def make_student(base,kind,seed,channels):
    assert kind in MODES and seed in SEEDS
    torch.manual_seed(seed)
    m=copy.deepcopy(base).float().eval()
    m.args=SimpleNamespace(**DEFAULT_CFG_DICT)
    for p in m.parameters():p.requires_grad_(False)
    head=m.model[-1]
    assert head.nc==80 and head.reg_max==16 and list(map(int,head.stride))==[8,16,32]
    for name,p in head.named_parameters():
        if not name.startswith('dfl.'):p.requires_grad_(True)
    if kind!='native_head':m.add_module('rail_detail',DetailInjection(channels[0],channels[1],kind))
    return m.eval()

def adapted_features(m,features):
    p2,p3,p4,p5=features
    if hasattr(m,'rail_detail'):p3=m.rail_detail(p2,p3)
    return [p3,p4,p5]

def raw_head(m,features):
    """Training raw logits exactly as pinned native Detect, no decoding."""
    a=adapted_features(m,features);h=m.model[-1]
    return [torch.cat((h.cv2[i](v),h.cv3[i](v)),dim=1) for i,v in enumerate(a)]

def predict(m,features):
    return m.model[-1](adapted_features(m,features))[0]

def batch_schedule(groups,seed,epoch):
    rng=np.random.default_rng(seed+1009*epoch);n=max(map(len,groups.values()))
    order={}
    for g,v in sorted(groups.items()):
        assert v
        seq=[]
        while len(seq)<n:seq.extend(rng.permutation(len(v)).tolist())
        order[g]=[v[i] for i in seq[:n]]
    return [[order[g][j] for g in sorted(order)] for j in range(n)]

def collate_cache(paths):
    records=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    features=[torch.cat([r['features'][i].float() for r in records],dim=0) for i in range(4)]
    box=torch.cat([r['bboxes'] for r in records],dim=0)
    idx=torch.cat([torch.full((len(r['bboxes']),),i,dtype=torch.float32) for i,r in enumerate(records)])
    return features,dict(bboxes=box,batch_idx=idx,cls=torch.zeros((len(box),1)))

def fit_model(base,kind,seed,channels,cache,output,probe):
    m=make_student(base,kind,seed,channels)
    criterion=v8DetectionLoss(m)
    params=[p for p in m.parameters() if p.requires_grad]
    trainable={n for n,p in m.named_parameters() if p.requires_grad}
    before={n:v.detach().clone() for n,v in m.state_dict().items()}
    assert params and all(n.startswith(('model.22.','rail_detail.')) for n in trainable)
    assert not any(n.startswith('model.22.dfl.') for n in trainable)
    with torch.no_grad():
        raw=raw_head(m,probe);base_raw=raw_head(base,probe)
        assert all(torch.equal(a,b) for a,b in zip(raw,base_raw)),'initialization not identical'
        decoded,native=m.model[-1](adapted_features(m,probe))
        assert all(torch.equal(a,b) for a,b in zip(raw,native)),'raw head differs from native graph'
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=1e-4)
    start=time.monotonic();history=[];steps=0;exposure=Counter();detail_grad=False;head_grad=False
    for epoch in range(EPOCHS):
        vals=[]
        for paths in batch_schedule(cache,seed,epoch):
            opt.zero_grad(set_to_none=True);v=0.
            for j in range(0,len(paths),MICRO):
                pp=paths[j:j+MICRO];a,target=collate_cache(pp)
                loss=criterion(raw_head(m,a),target)[0].sum()/len(paths)
                assert torch.isfinite(loss) and loss.requires_grad
                loss.backward();v+=float(loss.detach())
            if not head_grad:
                head_grad=any(p.grad is not None and bool((p.grad!=0).any()) for p in m.model[-1].parameters() if p.requires_grad)
            if hasattr(m,'rail_detail') and not detail_grad:
                detail_grad=any(p.grad is not None and bool((p.grad!=0).any()) for p in m.rail_detail.parameters())
            norm=torch.nn.utils.clip_grad_norm_(params,10.)
            assert torch.isfinite(norm)
            opt.step();steps+=1;vals.append(v)
            exposure.update(cache.keys())
            if steps%25==0:print('DETAIL_STEP',kind,seed,epoch+1,steps,round(float(np.mean(vals)),6),flush=True)
        history.append(float(np.mean(vals)))
        print('DETAIL_TRAIN',kind,seed,epoch+1,steps,history[-1],flush=True)
    state=m.state_dict()
    assert all(torch.equal(v,before[n]) for n,v in state.items() if n not in trainable),'frozen state changed'
    delta=float(sum((state[n]-before[n]).square().sum() for n in trainable).sqrt())
    detail_delta=float(sum((state[n]-before[n]).square().sum() for n in trainable if n.startswith('rail_detail.')).sqrt()) if hasattr(m,'rail_detail') else 0.
    assert delta>0 and head_grad
    if kind!='native_head':assert detail_grad and detail_delta>0
    assert len(set(exposure.values()))==1
    # Export only trained model tensors, not source features or images.
    changed={n:state[n].detach().cpu() for n in sorted(trainable)}
    output.mkdir(parents=True,exist_ok=True)
    path=output/(kind+'.pt');torch.save(changed,path)
    restored=make_student(base,kind,seed,channels);q=restored.state_dict()
    loaded=torch.load(path,map_location='cpu',weights_only=True);assert set(loaded)==trainable
    q.update(loaded);restored.load_state_dict(q,strict=True)
    with torch.no_grad():torch.testing.assert_close(predict(m,probe),predict(restored,probe),rtol=0.,atol=0.)
    return restored,dict(mode=kind,seed=seed,steps=steps,epochs=EPOCHS,exposure=dict(exposure),
        losses=history,parameters=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in params),
        delta_l2=delta,detail_delta_l2=detail_delta,head_gradient=head_grad,detail_gradient=detail_grad,
        frozen_state_verified=True,reopen_verified=True,initial_identity_verified=True,seconds=time.monotonic()-start,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def counts(gt,p):
    from dense_rank import fp_types
    from railbench_diagnostics import capacity
    from visual import iou
    c=dict(fp_types(gt,p),frames=1,gt=len(gt))
    tp=capacity(iou(gt[:,2:6],p[:,:4])>=.75)
    c.update(tp75=tp,fp75=len(p)-tp,fn75=len(gt)-tp)
    return c

def source_rows(part):
    """Open one bounded archive session per locked shard, no raw file export."""
    import cv2
    from railbench_transfer import open_archive
    f=open_archive(3500)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:
            for i in range(0,len(part),2):
                batch=part[i:i+2];infos=[]
                for r in batch:
                    k=z.getinfo(r['info'].filename)
                    assert (k.CRC,k.file_size,k.compress_size,k.header_offset)==(r['info'].CRC,r['info'].file_size,r['info'].compress_size,r['info'].header_offset)
                    infos.append(k)
                f.prefetch(z,infos)
                for r,k in zip(batch,infos):
                    b=z.read(k);im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
                    assert im is not None and im.shape[:2]==(r['height'],r['width'])
                    yield dict(r,im=im,bytes_sha=hashlib.sha256(b).hexdigest())
                f.blocks.clear()
    finally:f.session.close()

def build_cache(base,parts,root,expected,out):
    from run_tone_mrsi import make_input
    from support_shards import atomic,digest
    root.mkdir(parents=True,exist_ok=False)
    groups=defaultdict(list);ident=[];channels=None;sample=None;used=0
    for part in parts:
        for r in source_rows(part):
            X,_,_,target=make_input([r],TRAIN_SIZE)
            with torch.no_grad():f=extract(base,X)
            c=[v.shape[1] for v in f]
            if channels is None:
                channels=c;sample=[v.detach().clone() for v in f]
                with torch.no_grad():torch.testing.assert_close(base(X)[0],predict(base,sample),rtol=0.,atol=0.)
                need=sum(v.numel()*2 for v in f)*expected['frames']
                assert shutil.disk_usage(root).free>need+2*1024**3,('insufficient local cache space',need)
            assert c==channels
            p=root/(r['id']+'.pt')
            torch.save(dict(features=[v.half() for v in f],bboxes=target['bboxes']),p)
            used+=p.stat().st_size;groups[r['group']].append(p)
            ident.append(dict(id=r['id'],group=r['group'],image_sha=r['bytes_sha'],label_sha=digest(r['gt'].tolist()),gt=len(r['gt'])))
        atomic(out,dict(status='INCOMPLETE',frames=len(ident),gt=sum(v['gt'] for v in ident),identity=ident,cache_bytes=used))
        print('DETAIL_CACHE',len(ident),expected['frames'],used,flush=True)
    assert len(ident)==len({r['id'] for r in ident})==expected['frames'] and sum(v['gt'] for v in ident)==expected['gt']
    atomic(out,dict(status='COMPLETE',frames=len(ident),gt=sum(v['gt'] for v in ident),identity=ident,cache_bytes=used,channels=channels))
    return groups,channels,sample

def evaluate(base,models,parts,expected,role,output):
    from dual_infer import prepare,unpack
    from support_shards import atomic,digest
    groups={};ident=[];timing=Counter()
    for part in parts:
        for r in source_rows(part):
            with torch.no_grad():
                X,meta=prepare([r['im']],EVAL_SIZE)
                t=time.monotonic();features=extract(base,X);timing['shared_features']+=time.monotonic()-t
                pred={}
                for name,m in models.items():
                    t=time.monotonic();p=predict(m,features);pred[name]=unpack(p,meta,EVAL_SIZE)[0];timing[name+'_head']+=time.monotonic()-t
            g=groups.setdefault(r['group'],{m:[Counter() for _ in GRID] for m in METHODS})
            for m,p in pred.items():
                for j,t in enumerate(GRID):g[m][j].update(counts(r['gt'],p[p[:,4]>=t]))
            ident.append(dict(id=r['id'],group=r['group'],image_sha=r['bytes_sha'],label_sha=digest(r['gt'].tolist()),gt=len(r['gt'])))
        atomic(output,dict(status='INCOMPLETE',role=role,identity=ident,groups=groups,timing=timing))
        print('DETAIL_EVAL',role,len(ident),expected['frames'],flush=True)
    assert len(ident)==len({r['id'] for r in ident})==expected['frames'] and sum(v['gt'] for v in ident)==expected['gt']
    result=dict(status='COMPLETE',role=role,identity=ident,groups=groups,timing=timing)
    atomic(output,result);return result

def calibrate(groups):
    base={g:v['raw'][GRID.index(.4)] for g,v in groups.items()}
    policy={}
    for m in METHODS:
        total=[Counter() for _ in GRID]
        for v in groups.values():
            for a,b in zip(total,v[m]):a.update(b)
        fp=[i for i in range(len(GRID)) if all(v[m][i]['fp']<=base[g]['fp'] for g,v in groups.items())]
        ok=[i for i in fp if all(v[m][i]['tp']>=base[g]['tp'] for g,v in groups.items())]
        order=lambda i:(total[i]['tp'],-total[i]['fp'],GRID[i])
        j=max(ok or fp,key=order);k=max((i for i,v in enumerate(total) if v['fp']<=sum(b['fp'] for b in base.values())),key=order)
        policy[m]=dict(strict=dict(threshold=GRID[j],eligible=bool(ok),tune=total[j]),pooled=dict(threshold=GRID[k],tune=total[k]))
    return policy

def summarize(groups,policy):
    out={}
    for m in METHODS:
        out[m]={}
        for label,t in [('fixed40',.4),('strict',policy[m]['strict']['threshold']),('pooled',policy[m]['pooled']['threshold'])]:
            i=GRID.index(t);per={g:v[m][i] for g,v in groups.items()};total=Counter()
            for v in per.values():total.update(v)
            out[m][label]=dict(threshold=t,counts=total,per_group=per,
                violations=[g for g,v in per.items() if v['tp']<groups[g]['raw'][GRID.index(.4)]['tp'] or v['fp']>groups[g]['raw'][GRID.index(.4)]['fp']])
    return out

def main():
    import cv2
    from railbench_transfer import open_archive
    from detail_development_plan import detail_plan
    from support_shards import atomic,digest
    from run_remaining_groups import LARGE_SHA
    from run_support_shard import sha
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    for k in ('prior','plan','reference','weights','output','cache'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(a.seed)
    assert sha(a.weights)==LARGE_SHA
    prior=json.loads(a.prior.read_text());locked=json.loads(a.plan.read_text());ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['policy']['plan_sha']==digest(prior)
    f=open_archive(300)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:plan,parts=detail_plan(z,prior)
        assert plan==locked
    finally:f.session.close()
    roles={r:[s for s in parts if s[0]['role']==r] for r in ('fit','tune','challenge')}
    base=YOLO(str(a.weights)).model.float().eval()
    for p in base.parameters():p.requires_grad_(False)
    a.output.mkdir(parents=True,exist_ok=True)
    state=dict(status='INCOMPLETE',seed=a.seed,plan_sha=digest(plan),base_sha=LARGE_SHA,
        training_size=TRAIN_SIZE,evaluation_size=EVAL_SIZE,epochs=EPOCHS,grid=list(GRID),models={},roles=plan['roles'])
    atomic(a.output/'fit_state.json',state)
    try:
        cache,channels,probe=build_cache(base,roles['fit'],a.cache,plan['roles']['fit'],a.output/'fit_manifest.json')
        assert set(cache)==set(g for g,v in plan['development'].items() if v['role']=='fit')
        state['fit_manifest_sha']=digest(json.loads((a.output/'fit_manifest.json').read_text()))
        models={'raw':base}
        for m in MODES:
            models[m],state['models'][m]=fit_model(base,m,a.seed,channels,cache,a.output/'weights',probe)
            atomic(a.output/'fit_state.json',state)
    finally:
        if a.cache.exists():shutil.rmtree(a.cache)
    state['status']='COMPLETE';atomic(a.output/'fit_state.json',state)
    tune=evaluate(base,models,roles['tune'],plan['roles']['tune'],'tune',a.output/'tune.json')
    # Old exact fixed counts, not bitwise scores across different runner CPUs.
    for g,v in tune['groups'].items():
        for t in (.25,.4):
            q={k:x for k,x in v['raw'][GRID.index(t)].items() if k not in ('tp75','fp75','fn75')}
            assert q==ref['tune_curves'][g]['raw'][ref['policy']['grid'].index(t)],('tune baseline mismatch',g,t,q)
    pol=calibrate(tune['groups'])
    record=dict(plan_sha=digest(plan),fit_sha=digest(state),tune_sha=digest(tune),grid=list(GRID),policy=pol)
    atomic(a.output/'policy.json',record)
    challenge=evaluate(base,models,roles['challenge'],plan['roles']['challenge'],'challenge',a.output/'challenge.json')
    for g,v in challenge['groups'].items():
        for t in (.25,.4):
            q={k:x for k,x in v['raw'][GRID.index(t)].items() if k not in ('tp75','fp75','fn75')}
            assert q==ref['challenge_curves'][g]['raw'][ref['policy']['grid'].index(t)],('challenge baseline mismatch',g,t,q)
    assert not set(x['id'] for x in tune['identity'])&set(x['id'] for x in challenge['identity'])
    result=dict(status='COMPLETE',seed=a.seed,plan_sha=digest(plan),fit_sha=digest(state),policy_sha=digest(record),challenge_sha=digest(challenge),
        roles=plan['roles'],summary=summarize(challenge['groups'],pol),
        scope='Development only; two seeds are repetitions, no new independent dataset or final method claim.')
    atomic(a.output/'result.json',result)
    print('DETAIL_SUMMARY',a.seed,json.dumps({m:{k:v['counts'] for k,v in x.items()} for m,x in result['summary'].items()}),flush=True)
if __name__=='__main__':main()
