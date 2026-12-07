"""Post-confirmation sensitivity analysis, fixed grid inherited from development.
No tuning of the group-risk method; report the descriptive empirical frontier.
"""
import argparse,csv,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'selective_recovery'))
from benchmark import SEEDS,CONDITIONS,load,simulate,edge_candidates,labels,fit,score,evaluate,global_links,add_boxes,save
THR=[round(t,3) for t in np.arange(.5,.951,.025)]
KEYS='tp fp fn idtp idfp idfn pair_tp pair_fp pair_fn links added'.split()
DEV={'00','02','06'}; CONFIRM={'01','03','04'}

def run(root,output,reference,confirm):
 start=time.monotonic();output.mkdir(parents=True,exist_ok=True);data=[];rows=[];files=sorted((root/'anno'/'mot').glob('*.gt'));station=lambda s:s.split('-')[1]
 assert len(files)==(10 if confirm else 3)
 for p in files:
  gt=load(p)
  for c in CONDITIONS:
   for seed in SEEDS:
    fs,ys,_=simulate(gt,c,seed);es=edge_candidates(fs);data.append((p.stem,c,seed,gt,fs,ys,es,labels(gt,fs,ys,es)))
 for held in sorted(CONFIRM if confirm else DEV):
  train=[d for d in data if station(d[0]) in (DEV if confirm else DEV-{held})];test=[d for d in data if station(d[0])==held];x,y,bx,by=[sum((d[-1][k] for d in train),[]) for k in range(4)];lm,bm=fit(x,y),fit(bx,by)
  for s,c,seed,gt,fs,ys,es,lab in test:
   score(es,lm,bm);cache={}
   for th in THR:
    links=global_links(len(fs),es,th);lk=tuple(sorted((e['i'],e['j']) for e in links))
    for bt in [0,*THR]:
     fills,_=add_boxes(fs,links,bt);fk=tuple(sorted((i,t,tuple(b)) for i,t,b in fills));k=(lk,fk)
     if k not in cache:cache[k]=evaluate(gt,fs,ys,links,fills)
     rows.append(dict(station=held,condition=c,link_threshold=th,box_threshold=bt,**cache[k]))
  print('complete station',held,flush=True)
 grouped=defaultdict(lambda:{k:0 for k in KEYS})
 for r in rows:
  for station_group,condition_group in [('all','all'),('all',r['condition']),(r['station'],'all')]:
   z=grouped[station_group,condition_group,r['link_threshold'],r['box_threshold']]
   for k in KEYS:z[k]+=r[k]
 ag=[]
 for (s,c,th,bt),z in sorted(grouped.items()):ag.append(dict(station=s,condition=c,link_threshold=th,box_threshold=bt,**z,idf1=2*z['idtp']/max(1,2*z['idtp']+z['idfp']+z['idfn'])))
 save(output/'aggregate.csv',ag)
 with reference.open() as f:ref=[x for x in csv.DictReader(f) if x['condition']=='all'];b=next(x for x in ref if x['method']=='fragments');g=next(x for x in ref if x['method']=='path_group' and float(x['operating'])==.2)
 q=[z for z in ag if z['station']=='all' and z['condition']=='all' and z['fp']<=int(g['fp']) and z['pair_fp']<=int(g['pair_fp'])];best=max(q,key=lambda x:x['tp']);bestid=max(q,key=lambda x:x['idf1']);gain=(int(g['tp'])-best['tp'])/max(1,best['tp']-int(b['tp']));s=dict(confirm=confirm,comparisons=len(rows),grid=len(THR)*(1+len(THR)),feasible=len(q),best=best,best_idf1=bestid,base={k:int(b[k]) for k in KEYS},group={**{k:int(g[k]) for k in KEYS},'idf1':float(g['idf1'])},relative_gain=gain,seconds=round(time.monotonic()-start,2));(output/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--confirm',action='store_true');a=p.parse_args();run(a.rail_root,a.output,a.reference,a.confirm)
