"""Fit real MOT17 sequences; score locked railway windows using frozen heads.

All learned models share the native box universe and frozen feature extractor.
No railway negative pseudo-labels. No test threshold fitting.
"""
import argparse,hashlib,json,time,copy
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from temporal_refinement import (MODES,GRID,RefinementHead,context_plan,pack,
    objective,sample_indices,target_rows,predict,nms,iou)
from temporal_refinement_native import Native
from temporal_features_fuzzy import GRID as RAW_GRID,SIZE
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from run_temporal_fuzzy import metric,mot_record_generator
from support_shards import atomic,digest

FIT=('02','04','05')
MOT_TUNE=('09',)
MOT_TEST=('10','11','13')
SEEDS=(42,43)
EPOCHS=6
METHODS=('raw','bank',*(f'{m}_{s}' for s in SEEDS for m in MODES))

def init(weights):
    torch.set_num_threads(2);cv2.setNumThreads(2)
    assert sha(weights)==LARGE_SHA
    model=YOLO(str(weights)).model.float().eval()
    return Native(model,SIZE)

def split_keys(keys,fit):
    keys=sorted(keys);n=len(keys)
    assert n>=144
    starts=[0,(n-48)//2,n-48] if fit else [0,n-48]
    out=[keys[s:s+48] for s in starts]
    assert len({k for r in out for k in r})==48*len(out)
    assert all(len(r)==48 and all(b==a+1 for a,b in zip(r,r[1:])) for r in out)
    return out

def mot_sources(root):
    from trackers import download_dataset
    download_dataset(name='mot17',split='val',asset=['frames','annotations'],output=str(root))
    return root/'mot17'/'val'

def mot_rows(native,root,scene,fit):
    from run_visual import mot_frames
    files=mot_frames(root,scene)
    gt=np.loadtxt(root/f'MOT17-{scene}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
    assert gt.shape[1]==9
    for j,keys in enumerate(split_keys(files,fit)):
        rows=[]
        for k,im,g,ident in mot_record_generator(files,gt,keys):
            r=native.infer(im,k,ident,g);rows.append(r)
        assert [r['index'] for r in rows]==keys
        print('REFINEMENT_CAPTURE',scene,j,len(rows),flush=True)
        yield rows

def attach_training(rows):
    for r in rows:
        r['targets']=target_rows(r['boxes'],r['gt'],r['meta'])

def plan_clips(clips):
    return [(g,rows,[(context_plan(rows,t,True),context_plan(rows,t,False)) for t in range(len(rows))]) for g,rows in clips]

def state_equal(a,b):
    return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)

def train_head(planned,mode,seed,dim):
    torch.manual_seed(seed);head=RefinementHead(dim,mode)
    before={n:v.detach().clone() for n,v in head.state_dict().items()}
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
    by={g:[] for g in FIT}
    for g,rows,plans in planned:
        for t,r in enumerate(rows):
            by[g].append((rows,t,plans[t][0 if mode=='spatial' else 1]))
    assert all(len(v)==144 for v in by.values())
    counts=Counter();steps=0;history=[];start=time.monotonic()
    for e in range(EPOCHS):
        rng=np.random.default_rng(seed+e*10007)
        perm={g:rng.permutation(len(v)) for g,v in by.items()}
        losses=Counter()
        for j in range(144):
            opt.zero_grad(set_to_none=True);n=0
            for g in FIT:
                rows,t,plan=by[g][perm[g][j]]
                ss=int(hashlib.sha256(f"{seed}:{e}:{rows[t]['id']}".encode()).hexdigest()[:16],16)
                idx=sample_indices(rows[t],ss)
                if not len(idx):
                    counts['no_supervision']+=1;continue
                p=pack(rows,t,idx,plan,True);o=head(p);loss,stats=objective(o,p)
                assert torch.isfinite(loss)
                (loss/len(FIT)).backward();n+=1
                losses.update(stats);counts.update(examples=len(idx),
                    positives=int((p['target']['label']==1).sum()),background=int((p['target']['label']==0).sum()),
                    association_pairs=int(p['assoc_mask'].sum()),positive_association=int((p['assoc_target'].bool()&p['assoc_mask']).sum()))
            if n:
                norm=torch.nn.utils.clip_grad_norm_(head.parameters(),5.)
                assert torch.isfinite(norm)
                opt.step();steps+=1
        history.append(dict(epoch=e+1,loss_sums=dict(losses),steps=steps))
        print('REFINEMENT_EPOCH',mode,seed,e+1,steps,dict(losses),flush=True)
    state={n:v.detach().cpu().clone() for n,v in head.state_dict().items()}
    assert steps>0 and counts['positives']>0 and counts['background']>0 and counts['positive_association']>0
    assert not state_equal(state,before)
    assert not torch.equal(state['encoder.0.weight'],before['encoder.0.weight'])
    assert not torch.equal(state['cls.weight'],before['cls.weight'])
    assert not torch.equal(state['reg.weight'],before['reg.weight'])
    assert not torch.equal(state['association.0.weight'],before['association.0.weight'])
    reopened=RefinementHead(dim,mode);reopened.load_state_dict(state,strict=True);reopened.eval();head.eval()
    for _,rows,plans in planned[:1]:
        t=0;idx=sample_indices(rows[t],seed)
        if len(idx):
            p=pack(rows,t,idx,plans[t][0 if mode=='spatial' else 1])
            with torch.no_grad():assert torch.equal(head(p)['logit'],reopened(p)['logit'])
    return state,dict(seed=seed,mode=mode,steps=steps,counts=dict(counts),history=history,
                      seconds=time.monotonic()-start,parameters=sum(p.numel() for p in head.parameters()))

def read_heads(bundle):
    p=torch.load(bundle,map_location='cpu',weights_only=True)
    assert p['version']==1 and p['weights_sha']==LARGE_SHA and p['fit_groups']==list(FIT)
    assert set(p['states'])==set(METHODS)-{'raw','bank'}
    heads={}
    for m in MODES:
        for s in SEEDS:
            k=f'{m}_{s}';h=RefinementHead(p['dim'],m)
            h.load_state_dict(p['states'][k],strict=True);h.eval()
            heads[k]=h
    return heads,p

def measure_rows(rows,heads):
    curves={m:[Counter() for _ in (RAW_GRID if m=='raw' else GRID)] for m in METHODS}
    diagnostics=Counter();timing=Counter();ids=[]
    for t,r in enumerate(rows):
        gt=r['gt'];raw=r['raw'];meta=r['meta'];b=r['boxes']
        low,_=metric(gt,raw,meta,False)
        u,_=metric(gt,b,meta,False)
        native,_=metric(gt,raw[raw[:,4]>=.4],meta,False)
        diagnostics.update(gt=native['gt'],native_tp40=native['tp'],native_fp40=native['fp'],
            native_low_tp=low['tp'],bank_oracle_tp=u['tp'],native_boxes=r['stats']['native'],extra_boxes=r['stats']['extra'])
        assert u['tp']>=low['tp']
        z=time.monotonic();plans={True:context_plan(rows,t,True),False:context_plan(rows,t,False)}
        timing['retrieval']+=time.monotonic()-z
        z=time.monotonic();outputs={'raw':raw,'bank':nms(b)}
        for k,h in heads.items():
            a=time.monotonic();outputs[k]=predict(h,rows,t,plans[h.mode=='spatial']);timing[k]+=time.monotonic()-a
        timing['all_heads']+=time.monotonic()-z
        for m,p in outputs.items():
            for j,th in enumerate(RAW_GRID if m=='raw' else GRID):
                v,_=metric(gt,p[p[:,4]>=th],meta,False);curves[m][j].update(v)
        ids.append(r['identity'])
    return dict(frames=len(rows),identity=ids,identity_sha=digest(ids),curves=curves,
                diagnostics=diagnostics,timing=timing)

def combine(clips):
    q={m:[Counter() for _ in (RAW_GRID if m=='raw' else GRID)] for m in METHODS}
    d=Counter()
    for c in clips:
        for m in METHODS:
            for a,b in zip(q[m],c['curves'][m]):a.update(b)
        d.update(c['diagnostics'])
    return dict(curves=q,diagnostics=d,frames=sum(c['frames'] for c in clips))

def fit(args):
    native=init(args.weights);root=mot_sources(args.root);clips=[];manifest={}
    for g in FIT:
        rr=list(mot_rows(native,root,g,True))
        for rows in rr:attach_training(rows);clips.append((g,rows))
        manifest[g]=[r['identity'] for rows in rr for r in rows]
    ids=[r['id'] for v in manifest.values() for r in v]
    assert len(ids)==len(set(ids))==432
    assert len({r['image_sha'] for v in manifest.values() for r in v})==432
    native.verify_frozen();dim=clips[0][1][0]['feat'].shape[1]
    assert all(r['feat'].shape[1]==dim for _,rr in clips for r in rr)
    planned=plan_clips(clips);states={};training={}
    args.output.mkdir(parents=True,exist_ok=True)
    receipt=dict(status='INCOMPLETE',version=1,weights_sha=LARGE_SHA,fit_groups=list(FIT),
        fit_manifest=manifest,fit_manifest_sha=digest(manifest),fit_frames=len(ids),dim=dim,training=training)
    atomic(args.output/'receipt.json',receipt)
    for s in SEEDS:
        for m in MODES:
            k=f'{m}_{s}';state,report=train_head(planned,m,s,dim)
            states[k]=state;training[k]=report;atomic(args.output/'receipt.json',receipt)
            torch.save(state,args.output/(k+'.pt'))
            print('REFINEMENT_FIT',k,report['steps'],report['counts'],flush=True)
    p=dict(version=1,weights_sha=LARGE_SHA,fit_groups=list(FIT),fit_manifest_sha=digest(manifest),dim=dim,states=states)
    bundle=args.output/'heads.pt';torch.save(p,bundle)
    heads,reopened=read_heads(bundle)
    assert all(state_equal(v,reopened['states'][k]) for k,v in states.items())
    # No model or threshold selection from these frames.
    del clips,planned,states,p,reopened
    import gc;gc.collect()
    tune={}
    for g in MOT_TUNE:
        rows=[measure_rows(rr,heads) for rr in mot_rows(native,root,g,False)]
        tune[g]=dict(clips=rows,**combine(rows))
    native.verify_frozen()
    receipt.update(status='COMPLETE',frozen_verified=True,bundle_sha=sha(bundle),mot_tune=tune,
                   motif='MOT17 group-disjoint development; no railway training.')
    atomic(args.output/'receipt.json',receipt)
    print('REFINEMENT_TRAIN_COMPLETE',len(ids),len(training),flush=True)

def score_clip(native,heads,records,name,has_ids,ref=None):
    clips=[];r=[];last=None
    for key,im,gt,identity in records:
        if r and (key!=last+1 or (im.shape[1],im.shape[0])!=r[-1]['meta'][4:]):
            clips.append(measure_rows(r,heads));r=[]
        r.append(native.infer(im,key,identity,gt));last=key
    if r:clips.append(measure_rows(r,heads))
    ids=[v for c in clips for v in c['identity']]
    v=combine(clips)
    if ref is not None:
        assert ids==ref['identity']
        for q,o in zip(v['curves']['raw'],ref['curves']['raw']):
            assert dict(q)=={k:o[k] for k in q},('raw replay differs',q,o)
    return dict(clip=name,frames=len(ids),identity=ids,identity_sha=digest(ids),
        segments=[x['frames'] for x in clips],curves=v['curves'],diagnostics=v['diagnostics'],
        raw_replay_exact=ref is not None)

def evaluate(args):
    native=init(args.weights);receipt=json.loads(args.receipt.read_text())
    assert receipt['status']=='COMPLETE' and receipt['frozen_verified'] and sha(args.bundle)==receipt['bundle_sha']
    heads,b=read_heads(args.bundle)
    assert b['fit_manifest_sha']==receipt['fit_manifest_sha']
    out=dict(status='INCOMPLETE',dataset=args.dataset,group=args.group,weights_sha=LARGE_SHA,
        bundle_sha=sha(args.bundle),fit_manifest_sha=b['fit_manifest_sha'],raw_grid=RAW_GRID,grid=GRID,clips=[])
    if args.dataset=='mot17':
        assert args.group in MOT_TEST
        root=mot_sources(args.root)
        out['role']='challenge'
        for j,rows in enumerate(mot_rows(native,root,args.group,False)):
            c=measure_rows(rows,heads);c.update(clip=str(j),segments=[c['frames']],raw_replay_exact=False)
            out['clips'].append(c);atomic(args.output,out)
    else:
        import run_scene_graph_tnorm as source
        old=source.score_clip
        source.score_clip=lambda det,records,name,has_ids,ref=None:score_clip(det,heads,records,name,has_ids,ref)
        try:
            if args.dataset=='freight':
                assert args.group in source.TUNE+source.EVAL
                source.freight(args,native,out)
            else:
                assert args.group in source.METRO_EVAL
                source.metro(args,native,out)
        finally:source.score_clip=old
    native.verify_frozen();out.update(status='COMPLETE',frozen_verified=True);atomic(args.output,out)
    print('REFINEMENT_SCORE_COMPLETE',args.dataset,args.group,sum(c['frames'] for c in out['clips']),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('fit')
    for k in ('weights','root','output'):a.add_argument('--'+k,type=Path,required=True)
    a=sub.add_parser('evaluate');a.add_argument('--dataset',choices=('freight','metro','mot17'),required=True);a.add_argument('--group',required=True)
    for k in ('weights','root','output','bundle','receipt'):a.add_argument('--'+k,type=Path,required=True)
    for k in ('reference','plan'):a.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.command=='fit':fit(a)
    else:evaluate(a)
if __name__=='__main__':main()
