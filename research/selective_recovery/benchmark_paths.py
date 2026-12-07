"""Exploratory or station-disjoint confirmation of the frozen path model."""
import argparse,json,time
from pathlib import Path
import numpy as np
from benchmark import (SEEDS,CONDITIONS,BUDGETS,THRESHOLDS,load,simulate,edge_candidates,labels,fit,score,evaluate,global_links,add_boxes,save,DATA_COMMIT)
from path_optimizer import solve,MAX_NODES,OUT_DEGREE
DEV={'00','02','06'}; CONFIRM={'01','03','04'}

def run(root,out,seeds,confirm):
 start=time.monotonic();files=sorted((root/'anno'/'mot').glob('*.gt'));scenes={p.stem:load(p) for p in files};station=lambda s:s.split('-')[1];stations=set(map(station,scenes))
 if confirm:assert stations==DEV|CONFIRM and len(files)==10
 else:assert stations==DEV and len(files)==3
 out.mkdir(parents=True,exist_ok=True);data=[];rows=[];solver=[];folds=[]
 for s,gt in scenes.items():
  for c in CONDITIONS:
   for seed in seeds:
    fs,ys,_=simulate(gt,c,seed);es=edge_candidates(fs);data.append((s,c,seed,gt,fs,ys,es,labels(gt,fs,ys,es)))
 for held in sorted(CONFIRM if confirm else DEV):
  train=[d for d in data if station(d[0]) in (DEV if confirm else DEV-{held})];test=[d for d in data if station(d[0])==held];x,y,bx,by=[sum((d[-1][k] for d in train),[]) for k in range(4)];lm,bm=fit(x,y),fit(bx,by);folds.append(dict(held_station=held,train_stations=' '.join(sorted(set(station(d[0]) for d in train))),train_edges=len(y),positive_edges=sum(y),train_boxes=len(by),positive_boxes=sum(by)))
  for s,c,seed,gt,fs,ys,es,lab in test:
   score(es,lm,bm);n=sum(len(f) for f in fs)
   def rec(method,op,box_th,l,f):rows.append(dict(scene=s,station=held,condition=c,seed=seed,method=method,operating=op,box_threshold=box_th,gt_boxes=len(gt),input_boxes=n,fragments=len(fs),**evaluate(gt,fs,ys,l,f)))
   rec('fragments',0,0,[],[])
   for th in THRESHOLDS:
    l=global_links(len(fs),es,th);rec('global_link',th,0,l,[])
    for bt in [0,*THRESHOLDS]:
     f,_=add_boxes(fs,l,bt);rec('global_linear' if bt==0 else 'global_selective',th,bt,l,f)
   for b in BUDGETS:
    for name,g in [('path_local',False),('path_group',True)]:
     l,f,meta=solve(es,len(fs),b*len(fs),b*n,g);rec(name,b,.5,l,f);solver.append(dict(scene=s,condition=c,seed=seed,method=name,budget=b,**meta))
  print('completed station',held,flush=True)
 save(out/'per_trial.csv',rows);save(out/'solver.csv',solver);save(out/'folds.csv',folds)
 ag=[];keys='tp fp fn idtp idfp idfn pair_tp pair_fp pair_fn links added'.split()
 for c in ['all',*CONDITIONS]:
  for method,op,bt in sorted(set((r['method'],r['operating'],r['box_threshold']) for r in rows)):
   rr=[r for r in rows if r['method']==method and r['operating']==op and r['box_threshold']==bt and (c=='all' or r['condition']==c)];z={k:sum(r[k] for r in rr) for k in keys};ag.append(dict(condition=c,method=method,operating=op,box_threshold=bt,trials=len(rr),**z,recall=z['tp']/max(1,z['tp']+z['fn']),precision=z['tp']/max(1,z['tp']+z['fp']),idf1=2*z['idtp']/max(1,2*z['idtp']+z['idfp']+z['idfn']),pair_f1=2*z['pair_tp']/max(1,2*z['pair_tp']+z['pair_fp']+z['pair_fn'])))
 save(out/'aggregate.csv',ag);(out/'manifest.json').write_text(json.dumps(dict(data_commit=DATA_COMMIT,confirm=confirm,train_stations=sorted(DEV),confirm_stations=sorted(CONFIRM),seeds=seeds,conditions=CONDITIONS,budgets=BUDGETS,thresholds=THRESHOLDS,max_nodes=MAX_NODES,out_degree=OUT_DEGREE,seconds=round(time.monotonic()-start,2),trials=len(rows),scope='controlled GT-derived fragment simulation; no real detector/tracker outputs'),indent=2));print('DONE',len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=SEEDS);p.add_argument('--confirm',action='store_true');a=p.parse_args();run(a.rail_root,a.output,a.seeds,a.confirm)
