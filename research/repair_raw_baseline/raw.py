"""Independent frame-confidence comparator for the same additional-box budget."""
import argparse,sys,json,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repair_geometry'))
from recovery import (group,remaining_gt,curve,select_threshold,role,RAIL_FIT,RAIL_TUNE,RAIL_TEST,MOT_FIT,MOT_TUNE,MOT_TEST,
    load,simulate,edge_candidates,score,global_links,pred_rows,simulate_proposals,actual_proposals,train,track,ByteTrackTracker,OCSORTTracker,
    SEEDS,CONDITIONS,BUDGETS,TH,iou,save,download_dataset)

def bundle(domain,scene,station,role,condition,seed,gt,base,props):
    bb=group(base);unmatched,tp=remaining_gt(gt,base);entries=[];ident=int(np.max(base[:,1],initial=0))+1
    for t,p in sorted(props.items()):
        occupied=list(bb.get(t,np.empty((0,6)))[:,2:6])
        for r in p[np.argsort(-p[:,4],kind='stable')]:
            b=r[:4]
            if np.max(iou(b,occupied),initial=0)>=.5:continue
            occupied.append(b);entries.append((float(r[4]),ident,t,ident,b,'raw_threshold'));ident+=1
    entries.sort(key=lambda e:(-e[0],e[2],e[3]))
    return dict(domain=domain,scene=scene,station=station,role=role,condition=condition,seed=seed,gt=gt,base=base,unmatched=unmatched,base_tp=tp,entries=entries)

def evaluate(domain,bundles,out):
    ranks={(i,'raw_threshold'):(b['entries'],curve(b,b['entries'])) for i,b in enumerate(bundles)}
    chosen={str(v):select_threshold(bundles,ranks,'raw_threshold',v) for v in BUDGETS}
    rows=[];curves=[]
    for i,b in enumerate(bundles):
        if b['role']=='fit':continue
        n=len(b['base'])
        for th,(tp,fp,k) in ranks[i,'raw_threshold'][1].items():
            curves.append(dict(domain=domain,scene=b['scene'],station=b['station'],role=b['role'],condition=b['condition'],seed=b['seed'],method='raw_threshold',threshold=th,base=n,added_tp=tp,added_fp=fp,added=k,base_tp=b['base_tp'],gt=len(b['gt'])))
        for budget in BUDGETS:
            th=chosen[str(budget)]['threshold'];tp,fp,k=ranks[i,'raw_threshold'][1][th]
            rows.append(dict(domain=domain,scene=b['scene'],station=b['station'],role=b['role'],condition=b['condition'],seed=b['seed'],method='raw_threshold',budget=budget,threshold=th,base=n,added_tp=tp,added_fp=fp,added=k,base_tp=b['base_tp'],gt=len(b['gt'])))
    ag=[]
    for rr in ['tune','test']:
        for budget in BUDGETS:
            r=[x for x in rows if x['role']==rr and x['budget']==budget]
            z={k:sum(x[k] for x in r) for k in ['base','base_tp','gt','added_tp','added_fp','added']}
            ag.append(dict(domain=domain,role=rr,budget=budget,threshold=chosen[str(budget)]['threshold'],**z))
    tc=[]
    for th in TH:
        r=[x for x in curves if x['role']=='test' and x['threshold']==float(th)]
        tc.append(dict(threshold=float(th),added_tp=sum(x['added_tp'] for x in r),added_fp=sum(x['added_fp'] for x in r)))
    p=out/domain;p.mkdir(parents=True,exist_ok=True);save(p/'threshold_curves.csv',curves);save(p/'selected_per_trial.csv',rows)
    summary=dict(domain=domain,chosen=chosen,aggregate=ag,test_curve=tc);(p/'summary.json').write_text(json.dumps(summary,indent=2));print('RAW_SUMMARY',json.dumps(summary),flush=True)

def main(rail,mot,out):
    lm,bm=train(rail);data=[]
    for p in sorted((rail/'anno'/'mot').glob('*.gt')):
        scene=p.stem;s=scene.split('-')[1];gt=load(p)
        for c in CONDITIONS:
            for seed in SEEDS:
                fs,_,_=simulate(gt,c,seed);es=edge_candidates(fs);score(es,lm,bm);links=global_links(len(fs),es,.65);base,_=pred_rows(fs,links)
                props=simulate_proposals(gt,base,c,seed)
                data.append(bundle('rail_controlled',scene,s,role(s,RAIL_FIT,RAIL_TUNE,RAIL_TEST),c,seed,gt,base,props))
        print('rail',scene,flush=True)
    evaluate('rail_controlled',data,out)
    download_dataset(name='mot17',split='val',asset=['annotations','detections'],output=str(mot))
    root=mot/'mot17'/'val';seqs=sorted(p for p in root.glob('MOT17-*-FRCNN') if (p/'gt'/'gt.txt').is_file() and (p/'det'/'det.txt').is_file());assert len(seqs)==7
    for name,cls in [('ByteTrack',ByteTrackTracker),('OC-SORT',OCSORTTracker)]:
        data=[]
        for seq in seqs:
            s=seq.name.split('-')[1];a,_=track(seq,cls);gt=np.loadtxt(seq/'gt'/'gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]>0)&(gt[:,7]==1),:6]
            data.append(bundle(name,seq.name,s,role(s,MOT_FIT,MOT_TUNE,MOT_TEST),'actual',0,gt,a,actual_proposals(seq)))
            print('mot',name,seq.name,flush=True)
        evaluate(name,data,out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.mot_root,a.output)
