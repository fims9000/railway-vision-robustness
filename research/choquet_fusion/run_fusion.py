"""New corruption seeds; previous models and task splits retained.
Use identical residual candidate boxes and fixed baseline assignment.
"""
import argparse,json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'proposal_stress'))
from stress import (source_base,simulate_static,artificial)
from rescue import (bundle,fit,predictions,prefix,aggregate_curve,pick,simulate_persistent,
    load,train,save,role,RAIL_FIT,RAIL_TUNE,RAIL_TEST,MOT_FIT,MOT_TUNE,MOT_TEST,
    CONDITIONS,SEEDS,BUDGETS,track,ByteTrackTracker,OCSORTTracker,download_dataset,actual_proposals)
from fusion import Fusion
NEW_SEEDS=(1103,1201,1301)
SYNTH=tuple(range(4101,4113))
METHODS=['raw','independent_lr','coherent_lr','coherent_gb','additive','pair_free','choquet_independent','choquet']
def learn(data):
    old,meta=fit(data)
    x=np.vstack([b['X'] for b in data if b['role']=='fit']);y=np.concatenate([b['y'] for b in data if b['role']=='fit'])
    new={k:Fusion(kind,ind).fit(x,y) for k,kind,ind in [('additive','add',False),('pair_free','free_pair',False),('choquet_independent','choquet',True),('choquet','choquet',False)]}
    return old,new,meta
def score_one(b,old,new,name):
    return new[name].predict(b['X']) if name in new else predictions(b,old,name)
def curves(data,old,new):
    return {(i,m):prefix(b,score_one(b,old,new,m)) for i,b in enumerate(data) for m in METHODS}
def tune(data,old,new):
    cc=curves(data,old,new);n=sum(len(b['base']) for b in data if b['role']=='tune')
    return {str(v):{m:pick(aggregate_curve(data,cc,m,'tune'),int(v*n)) for m in METHODS} for v in BUDGETS}
def evaluate(data,old,new,chosen,name,out):
    cc=curves(data,old,new);n=sum(len(b['base']) for b in data);g=sum(len(b['gt']) for b in data);base_tp=sum(b['base_tp'] for b in data);rr=[];trials=[]
    for v in BUDGETS:
        cap=int(v*n)
        for m in METHODS:
            c=aggregate_curve(data,cc,m,'test');_,atp,afp=pick(c,cap);th,dt,df=chosen[str(v)][m]
            tp=fp=0
            for i,b in enumerate(data):
                scores,counts=cc[i,m];k=int(np.sum(scores>=th));a,z=map(int,counts[k]);tp+=a;fp+=z
                trials.append(dict(domain=name,scene=b['scene'],station=b['station'],condition=b['condition'],seed=b['seed'],method=m,budget=v,threshold=th,added_tp=a,added_fp=z,base=len(b['base']),base_tp=b['base_tp'],gt=len(b['gt'])))
            rr.append(dict(domain=name,budget=v,method=m,threshold=th,dev_tp=int(dt),dev_fp=int(df),fixed_tp=tp,fixed_fp=fp,fp_cap=cap,matched_tp=int(atp),matched_fp=int(afp),base=n,base_tp=base_tp,gt=g,trials=len(data)))
    p=out/name;p.mkdir(parents=True,exist_ok=True);save(p/'aggregate.csv',rr);save(p/'per_trial.csv',trials)
    s=dict(domain=name,base=n,base_tp=base_tp,gt=g,scenes=len(set(b['scene'] for b in data)),trials=len(data),results=rr,capacities={k:v.audit() for k,v in new.items()})
    (p/'summary.json').write_text(json.dumps(s,indent=2));print('FUSION_SUMMARY',json.dumps(s),flush=True)
def main(rail,mot,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);lm,bm=train(rail);dev=[]
    for p in sorted((rail/'anno'/'mot').glob('*.gt')):
        s=p.stem.split('-')[1]
        if s not in RAIL_FIT|RAIL_TUNE:continue
        gt=load(p)
        for c in CONDITIONS:
            for seed in SEEDS:
                base=source_base(gt,c,seed,lm,bm);props=simulate_persistent(gt,base,c,seed)
                dev.append(bundle('rail_development',p.stem,s,role(s,RAIL_FIT,RAIL_TUNE,RAIL_TEST),c,seed,gt,base,props))
    old,new,meta=learn(dev);chosen=tune(dev,old,new);print('TRAIN_RAIL',json.dumps(dict(meta=meta,chosen=chosen)),flush=True)
    for name,generator in [('rail_new_masks',simulate_persistent),('rail_static_clutter',simulate_static)]:
        data=[]
        for p in sorted((rail/'anno'/'mot').glob('*.gt')):
            s=p.stem.split('-')[1]
            if s not in RAIL_TEST:continue
            gt=load(p)
            for c in CONDITIONS:
                for seed in NEW_SEEDS:
                    base=source_base(gt,c,seed,lm,bm);props=generator(gt,base,c,seed)
                    data.append(bundle(name,p.stem,s,'test',c,seed,gt,base,props))
            print(name,p.stem,flush=True)
        evaluate(data,old,new,chosen,name,out)
    data=[]
    for seed in SYNTH:
        gt,family=artificial(seed)
        for c in ['light','heavy']:
            base=source_base(gt,c,seed,lm,bm);props=simulate_static(gt,base,c,seed)
            data.append(bundle('new_artificial',f'sim_{seed}',family,'test',c,seed,gt,base,props))
    evaluate(data,old,new,chosen,'new_artificial',out)
    download_dataset(name='mot17',split='val',asset=['annotations','detections'],output=str(mot))
    root=mot/'mot17'/'val';seqs=sorted(p for p in root.glob('MOT17-*-FRCNN') if (p/'gt'/'gt.txt').is_file() and (p/'det'/'det.txt').is_file());assert len(seqs)==7
    for name,cls in [('ByteTrack',ByteTrackTracker),('OC-SORT',OCSORTTracker)]:
        data=[]
        for seq in seqs:
            s=seq.name.split('-')[1];a,_=track(seq,cls);gt=np.loadtxt(seq/'gt'/'gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]>0)&(gt[:,7]==1),:6]
            data.append(bundle(name,seq.name,s,role(s,MOT_FIT,MOT_TUNE,MOT_TEST),'actual',0,gt,a,actual_proposals(seq)))
        old,new,meta=learn(data);chosen=tune(data,old,new)
        evaluate([b for b in data if b['role']=='test'],old,new,chosen,name,out)
    (out/'manifest.json').write_text(json.dumps(dict(scope='new synthetic corruption seeds on previously inspected RailEye scenes and newly generated artificial scenes; actual MOT17 split exploratory; no image inference',methods=METHODS,new_seeds=NEW_SEEDS,synthetic_seeds=SYNTH,seconds=round(time.monotonic()-start,2)),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.mot_root,a.output)
