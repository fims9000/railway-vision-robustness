"""Locked score models: new corruption realizations and independent artificial scenes."""
import argparse,sys,json,time,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'proposal_rescue'))
from rescue import (bundle,fit,predictions,prefix,aggregate_curve,pick,simulate_persistent,
    simulate_proposals,load,simulate,edge_candidates,score,global_links,pred_rows,train,save,
    role,RAIL_FIT,RAIL_TUNE,RAIL_TEST,CONDITIONS,SEEDS,METHODS,BUDGETS)
NEW_SEEDS=(809,907,1009)
SYNTHETIC_SEEDS=tuple(range(3101,3113))

def source_base(gt,c,seed,lm,bm):
    fs,_,_=simulate(gt,c,seed);es=edge_candidates(fs);score(es,lm,bm);links=global_links(len(fs),es,.65);return pred_rows(fs,links)[0]

def simulate_static(gt,base,condition,seed):
    # Alternative background error model, not fit to the original results:
    # stationary object clusters with confidence comparable to real proposals.
    p=simulate_proposals(gt,base,condition,seed);rng=np.random.default_rng(seed+900001);extra=defaultdict(list)
    for ident in sorted(set(gt[:,1])):
        x=gt[gt[:,1]==ident];x=x[np.argsort(x[:,0])]
        if len(x)<3 or rng.random()>.8:continue
        row=x[len(x)//2];b=row[2:6].copy()
        b[:2]+=np.array([rng.choice([-1,1])*rng.uniform(.8,2.4),rng.uniform(-1.0,1.0)])*b[2:]
        q0=float(rng.beta(2.2,3.8))
        for r in x:
            if rng.random()<.30:continue
            bb=b.copy();bb[:2]+=rng.normal(0,.035,2)*b[2:];q=float(np.clip(q0+rng.normal(0,.075),0,1))
            extra[int(r[0])].append([*bb,q])
    for t,v in extra.items():p[t]=np.vstack([p.get(t,np.empty((0,5))),np.asarray(v)])
    return p

def artificial(seed):
    # Independent parametric box sequences; no image content and no
    # empirical safety claim. Three predeclared geometry families.
    rng=np.random.default_rng(seed);family=(seed-SYNTHETIC_SEEDS[0])%3
    T=96;W=640;H=480;rows=[];num=(5,8,11)[family]
    phase=rng.uniform(0,2*np.pi);cam=rng.uniform(.1,.8)
    for ident in range(1,num+1):
        direction=rng.choice([-1,1]);start=rng.integers(0,16);end=rng.integers(75,T+1)
        h=rng.uniform(28,110);w=h*rng.uniform(.30,.48);v=direction*rng.uniform(.9,4.0)
        x0=rng.uniform(60,300) if direction>0 else rng.uniform(340,580)
        y0=rng.uniform(130,400);dv=rng.uniform(-.015,.015)
        # Dense crossing family has similar vertical positions and opposing motion.
        if family==1:y0=rng.uniform(225,295);x0=rng.uniform(90,220) if direction>0 else rng.uniform(420,550);v=direction*rng.uniform(3,5)
        vy=rng.uniform(-.4,.4);a=rng.uniform(-.012,.012)
        for t in range(int(start),int(end)):
            u=t-start
            x=x0+v*u+.5*a*u*u+cam*t+6*np.sin(t/24+phase)
            y=y0+vy*u+2*np.sin(t/18+phase)
            scale=np.exp(dv*u/3)
            ww=w*scale;hh=h*scale
            if ww/2<x<W-ww/2 and hh/2<y<H-hh/2:rows.append([t,ident,x-ww/2,y-hh/2,ww,hh])
    a=np.asarray(rows,float).reshape(-1,6)
    return a[np.lexsort((a[:,1],a[:,0]))],['sparse','crossing','dense'][family]

def frozen_fit(rail,lm,bm):
    data=[]
    for p in sorted((rail/'anno'/'mot').glob('*.gt')):
        scene=p.stem;s=scene.split('-')[1]
        if s not in RAIL_FIT|RAIL_TUNE:continue
        gt=load(p)
        for c in CONDITIONS:
            for seed in SEEDS:
                base=source_base(gt,c,seed,lm,bm);props=simulate_persistent(gt,base,c,seed)
                data.append(bundle('rail_development',scene,s,role(s,RAIL_FIT,RAIL_TUNE,RAIL_TEST),c,seed,gt,base,props))
    models,meta=fit(data);curves={}
    for i,b in enumerate(data):
        for m in METHODS:curves[i,m]=prefix(b,predictions(b,models,m))
    n=sum(len(b['base']) for b in data if b['role']=='tune')
    chosen={str(v):{m:pick(aggregate_curve(data,curves,m,'tune'),int(v*n)) for m in METHODS} for v in BUDGETS}
    return models,meta,chosen

def evaluate(name,data,models,chosen,out):
    curves={}
    for i,b in enumerate(data):
        for m in METHODS:curves[i,m]=prefix(b,predictions(b,models,m))
    n=sum(len(b['base']) for b in data);base_tp=sum(b['base_tp'] for b in data);gt=sum(len(b['gt']) for b in data)
    rr=[];trials=[]
    for v in BUDGETS:
        cap=int(v*n)
        for m in METHODS:
            c=aggregate_curve(data,curves,m,'test');_,atp,afp=pick(c,cap)
            th,dt,df=chosen[str(v)][m]
            tp=fp=0
            for i,b in enumerate(data):
                scores,counts=curves[i,m];k=int(np.sum(scores>=th));a,z=map(int,counts[k]);tp+=a;fp+=z
                trials.append(dict(domain=name,scene=b['scene'],station=b['station'],condition=b['condition'],seed=b['seed'],method=m,budget=v,threshold=th,added_tp=a,added_fp=z,base=len(b['base']),base_tp=b['base_tp'],gt=len(b['gt'])))
            rr.append(dict(domain=name,budget=v,method=m,threshold=th,dev_tp=int(dt),dev_fp=int(df),fixed_tp=tp,fixed_fp=fp,fp_cap=cap,matched_tp=int(atp),matched_fp=int(afp),base=n,base_tp=base_tp,gt=gt,trials=len(data)))
    p=out/name;p.mkdir(parents=True,exist_ok=True);save(p/'aggregate.csv',rr);save(p/'per_trial.csv',trials)
    s=dict(domain=name,base=n,base_tp=base_tp,gt=gt,scenes=len(set(b['scene'] for b in data)),trials=len(data),results=rr)
    (p/'summary.json').write_text(json.dumps(s,indent=2));print('STRESS_SUMMARY',json.dumps(s),flush=True)

def main(rail,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);lm,bm=train(rail);models,meta,chosen=frozen_fit(rail,lm,bm)
    (out/'frozen_thresholds.json').write_text(json.dumps(dict(training=meta,chosen=chosen),indent=2))
    print('FROZEN',json.dumps(dict(training=meta,chosen=chosen)),flush=True)
    for name,generator in [('rail_new_masks',simulate_persistent),('rail_static_clutter',simulate_static)]:
        data=[]
        for p in sorted((rail/'anno'/'mot').glob('*.gt')):
            scene=p.stem;s=scene.split('-')[1]
            if s not in RAIL_TEST:continue
            gt=load(p)
            for c in CONDITIONS:
                for seed in NEW_SEEDS:
                    base=source_base(gt,c,seed,lm,bm);props=generator(gt,base,c,seed)
                    data.append(bundle(name,scene,s,'test',c,seed,gt,base,props))
            print(name,scene,flush=True)
        evaluate(name,data,models,chosen,out)
    data=[]
    for seed in SYNTHETIC_SEEDS:
        gt,family=artificial(seed)
        for c in ['light','heavy']:
            base=source_base(gt,c,seed,lm,bm);props=simulate_static(gt,base,c,seed)
            data.append(bundle('independent_artificial',f'sim_{seed}',family,'test',c,seed,gt,base,props))
        print('artificial',seed,family,len(gt),flush=True)
    evaluate('independent_artificial',data,models,chosen,out)
    (out/'manifest.json').write_text(json.dumps(dict(scope='frozen models from RailEye development; new masks on inspected stations and independently generated synthetic scenes; no image inference',new_seeds=NEW_SEEDS,artificial_seeds=SYNTHETIC_SEEDS,seconds=round(time.monotonic()-start,2)),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.output)
