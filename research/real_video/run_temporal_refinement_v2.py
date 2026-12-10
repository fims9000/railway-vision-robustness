"""Train conservative refinement on MOT and locked public railway fit routes.
Reuse the native extraction/metric/source contracts, not old learned weights.
"""
import argparse,json,time,zipfile,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import run_temporal_refinement as old
import temporal_refinement_v2 as v2
from temporal_refinement import pack
from support_shards import atomic,digest
from run_support_shard import sha
from run_remaining_groups import LARGE_SHA

FIT_MOT=('02','04')
VALID_MOT='05'
FIT_RAIL=('Biederitz_Leipzig','Hamburg_Frankfurt','Hannover_BadBentheim','Magdeburg_Leipzig')
VALID_RAIL=('Itzehoe_Westerland','Rheine_Berlin')
FIT=FIT_MOT+FIT_RAIL
METHODS=('raw','bank',*(f'{m}_{s}' for s in v2.SEEDS for m in v2.MODES))
EPOCHS=6
CHECKPOINTS=(2,4,6)

def mot_clips(native,root,scene,length):
    from run_visual import mot_frames
    from run_temporal_fuzzy import mot_record_generator
    files=mot_frames(root,scene);keys=sorted(files);n=len(keys)
    starts=[0,(n-length)//2,n-length] if length==96 else [0,n-length]
    assert n>=len(starts)*length
    clips=[keys[s:s+length] for s in starts]
    assert len({k for r in clips for k in r})==len(clips)*length
    gt=np.loadtxt(root/f'MOT17-{scene}-FRCNN'/'gt'/'gt.txt',delimiter=',',ndmin=2)
    for j,ks in enumerate(clips):
        rr=[native.infer(im,k,ident,g) for k,im,g,ident in mot_record_generator(files,gt,ks)]
        assert [r['index'] for r in rr]==ks
        print('V2_MOT_CAPTURE',scene,j,len(rr),flush=True)
        yield rr

def rail_clips(native,prior,locked):
    from detail_development_plan import detail_plan
    from detail_detector import source_rows
    from railbench_transfer import open_archive
    f=open_archive(300)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:plan,parts=detail_plan(z,json.loads(prior.read_text()))
        assert plan==json.loads(locked.read_text())
    finally:f.session.close()
    # Read only actual public fit/tune images, never challenge images.
    for part in parts:
        if part[0]['role']=='challenge':continue
        for r in source_rows(part):
            assert r['group'] in FIT_RAIL+VALID_RAIL
            ident=dict(id=r['id'],image_sha=r['bytes_sha'],label_sha=digest(r['gt'].tolist()),index=0)
            row=native.infer(r['im'],0,ident,r['gt'])
            yield r['group'],[row]
        print('V2_RAIL_CAPTURE',part[0]['role'],len(part),flush=True)

def attach(rows,still):
    for r in rows:r['targets']=v2.supervision(r)
    return v2.plans(rows,still)

def validation(head,valid):
    out={}
    for g,rows,pp in valid:
        v=out.setdefault(g,{'raw':Counter(),'head':Counter()})
        for t,r in enumerate(rows):
            p=v2.predict(head,rows,t,pp[t][0 if head.mode=='spatial' else 1])
            for k,boxes in [('raw',r['raw']),('head',p)]:
                q,_=old.metric(r['gt'],boxes[boxes[:,4]>=.4],r['meta'],False)
                v[k].update(q)
    return out

def train_head(fit,valid,dim,mode,seed):
    torch.manual_seed(seed);h=v2.ConservativeHead(dim,mode)
    params=[p for p in h.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=1e-3)
    initial={n:p.clone() for n,p in h.state_dict().items()}
    entries=[(g,rows,t,pp[t][0 if mode=='spatial' else 1]) for g,rows,pp in fit for t in range(len(rows))]
    count=Counter();history=[];best=None;steps=0
    h.eval();init_val=validation(h,valid)
    for ep in range(1,EPOCHS+1):
        h.train();rng=np.random.default_rng(seed+ep*10007)
        perm=rng.permutation(len(entries));losses=Counter();visits=Counter()
        for start in range(0,len(perm),4):
            chunk=perm[start:start+4];opt.zero_grad(set_to_none=True);n=0
            for j in chunk:
                g,rows,t,plan=entries[j];r=rows[t];visits[g]+=1
                if not len(r['boxes']):continue
                idx=np.arange(len(r['boxes']))
                # Context dropout is deterministic and shared across modes.
                if rng.random()<.2:plan=v2.no_context(r,t)
                p=pack(rows,t,idx,plan,True);o=h(p);loss,stats=v2.objective(o,p)
                assert torch.isfinite(loss);(loss/len(chunk)).backward();n+=1
                losses.update(stats);tt=p['target']
                count.update(candidates=len(idx),positive=int((tt['decision']>0).sum()),
                    background=int((tt['decision_valid']&(tt['decision']==0)).sum()),
                    ignored=int((~tt['decision_valid']).sum()),assoc_pairs=int(p['assoc_mask'].sum()))
            if n:
                norm=torch.nn.utils.clip_grad_norm_(params,5.);assert torch.isfinite(norm)
                opt.step();steps+=1
        assert sum(visits.values())==len(entries)
        log=dict(epoch=ep,steps=steps,visits=dict(visits),loss_sums=dict(losses))
        if ep in CHECKPOINTS:
            h.eval();val=validation(h,valid);key=v2.validation_key(val,ep)
            log.update(validation=val,checkpoint_key=list(key))
            if best is None or key<best[0]:best=(key,ep,{n:p.clone() for n,p in h.state_dict().items()})
        history.append(log)
        print('V2_EPOCH',mode,seed,ep,steps,json.dumps(log),flush=True)
    assert best is not None and count['positive']>0 and count['background']>0 and count['assoc_pairs']>0
    state=best[2]
    assert not torch.equal(state['cls.weight'],initial['cls.weight'])
    assert not torch.equal(state['encoder.0.weight'],initial['encoder.0.weight'])
    assert torch.equal(state['reg.weight'],initial['reg.weight'])
    h.load_state_dict(state,strict=True);h.eval()
    return state,dict(seed=seed,mode=mode,steps=steps,counts=dict(count),history=history,
        selected_epoch=best[1],initial_validation=init_val,parameters=sum(p.numel() for p in params))

def read_heads(bundle):
    p=torch.load(bundle,map_location='cpu',weights_only=True)
    assert p['version']==2 and p['weights_sha']==LARGE_SHA and p['fit_groups']==list(FIT)
    assert set(p['states'])==set(METHODS)-{'raw','bank'}
    heads={}
    for mode in v2.MODES:
        for seed in v2.SEEDS:
            k=f'{mode}_{seed}';h=v2.ConservativeHead(p['dim'],mode)
            h.load_state_dict(p['states'][k],strict=True);heads[k]=h.eval()
    return heads,p

def bind():
    old.MODES=v2.MODES;old.GRID=v2.GRID;old.METHODS=METHODS;old.FIT=FIT
    old.predict=v2.predict;old.read_heads=read_heads

def fit(args):
    bind();native=old.init(args.weights);root=old.mot_sources(args.root)
    fit=[];valid=[];manifest={g:[] for g in FIT};val_manifest={g:[] for g in (VALID_MOT,)+VALID_RAIL}
    def add(g,rr,is_fit,still):
        target=fit if is_fit else valid;man=manifest if is_fit else val_manifest
        man[g].extend(r['identity'] for r in rr)
        target.append((g,rr,attach(rr,still)))
    args.output.mkdir(parents=True,exist_ok=True)
    for g in FIT_MOT:
        for rr in mot_clips(native,root,g,96):add(g,rr,True,False)
    for rr in mot_clips(native,root,VALID_MOT,48):add(VALID_MOT,rr,False,False)
    for g,rr in rail_clips(native,args.prior,args.plan):add(g,rr,g in FIT_RAIL,True)
    assert {g:len(v) for g,v in manifest.items()}==dict(zip(FIT,(288,288,90,77,101,102)))
    assert {g:len(v) for g,v in val_manifest.items()}==dict(zip((VALID_MOT,)+VALID_RAIL,(96,47,37)))
    all_ids=[r for v in [*manifest.values(),*val_manifest.values()] for r in v]
    assert len(all_ids)==len({r['id'] for r in all_ids})==len({r['image_sha'] for r in all_ids})
    dim=fit[0][1][0]['feat'].shape[1];states={};training={}
    native.verify_frozen()
    receipt=dict(status='INCOMPLETE',version=2,weights_sha=LARGE_SHA,fit_groups=list(FIT),
        fit_manifest=manifest,fit_manifest_sha=digest(manifest),val_manifest=val_manifest,
        val_manifest_sha=digest(val_manifest),fit_frames=946,val_frames=180,dim=dim,training=training,
        rail_plan_sha=digest(json.loads(args.plan.read_text())))
    atomic(args.output/'receipt.json',receipt)
    for seed in v2.SEEDS:
        for mode in v2.MODES:
            key=f'{mode}_{seed}';state,report=train_head(fit,valid,dim,mode,seed)
            states[key]=state;training[key]=report;torch.save(state,args.output/(key+'.pt'))
            atomic(args.output/'receipt.json',receipt)
    bundle=args.output/'heads.pt'
    torch.save(dict(version=2,weights_sha=LARGE_SHA,fit_groups=list(FIT),fit_manifest_sha=digest(manifest),dim=dim,states=states),bundle)
    heads,reopened=read_heads(bundle)
    assert all(old.state_equal(state,reopened['states'][k]) for k,state in states.items())
    del fit,valid,states,reopened
    import gc;gc.collect()
    tune={}
    for g in old.MOT_TUNE:
        rr=[old.measure_rows(rows,heads) for rows in old.mot_rows(native,root,g,False)]
        tune[g]=dict(clips=rr,**old.combine(rr))
    fit_val={r['image_sha'] for r in all_ids}
    assert all(v['image_sha'] not in fit_val for x in tune.values() for c in x['clips'] for v in c['identity'])
    native.verify_frozen();receipt.update(status='COMPLETE',bundle_sha=sha(bundle),frozen_verified=True,mot_tune=tune)
    atomic(args.output/'receipt.json',receipt)
    print('V2_TRAIN_COMPLETE',946,180,len(training),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('fit')
    for k in ('weights','root','output','prior','plan'):a.add_argument('--'+k,type=Path,required=True)
    a=sub.add_parser('evaluate');a.add_argument('--dataset',choices=('freight','metro','mot17'),required=True);a.add_argument('--group',required=True)
    for k in ('weights','root','output','bundle','receipt'):a.add_argument('--'+k,type=Path,required=True)
    for k in ('reference','plan'):a.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.command=='fit':fit(a)
    else:
        bind();old.evaluate(a)

if __name__=='__main__':main()
