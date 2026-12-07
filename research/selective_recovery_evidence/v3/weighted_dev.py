"""Development-only ablation. Fetch RailEye3D directly; no source rows exported."""
import argparse,json,time
from pathlib import Path
from collections import defaultdict,Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'selective_recovery'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'selective_recovery_weighted'))
from benchmark import *
from path_optimizer import solve
from weighted import solve_weighted

def run(root,out):
 start=time.monotonic();data=[];rows=[];solver=[];out.mkdir(parents=True,exist_ok=True)
 for p in sorted((root/'anno'/'mot').glob('*.gt')):
  if p.stem.split('-')[1] not in {'00','02','06'}:continue
  gt=load(p)
  for c in CONDITIONS:
   for seed in SEEDS:
    fs,ys,_=simulate(gt,c,seed);es=edge_candidates(fs);data.append((p.stem,c,seed,gt,fs,ys,es,labels(gt,fs,ys,es)))
 assert len(data) in {45,60}
 for held in ['00','02','06']:
  tr=[d for d in data if d[0].split('-')[1]!=held];te=[d for d in data if d[0].split('-')[1]==held]
  x,y,bx,by=[sum((d[-1][k] for d in tr),[]) for k in range(4)];lm,bm=fit(x,y),fit(bx,by)
  for s,c,seed,gt,fs,ys,es,_ in te:
   score(es,lm,bm);n=sum(map(len,fs))
   def rec(method,op,l,f,meta=None):
    _,ids=pred_rows(fs,l,f);clusters=defaultdict(list)
    for i,j in enumerate(ids):clusters[j].append(i)
    good=bad=0
    for nodes in clusters.values():
     for k,i in enumerate(nodes):
      for j in nodes[k+1:]:
       v=len(fs[i])*len(fs[j]);ok=ys[i]>0 and ys[i]==ys[j];good+=v*int(ok);bad+=v*int(not ok)
    rows.append(dict(scene=s,condition=c,seed=seed,method=method,operating=op,correct_observation_pairs=good,wrong_observation_pairs=bad,**evaluate(gt,fs,ys,l,f)))
    if meta is not None:solver.append(dict(scene=s,condition=c,seed=seed,method=method,operating=op,status=meta.get('status'),pool=meta.get('pool'),mipgap=meta.get('mipgap')))
   rec('fragments',0.,[],[])
   for th in [.55,.65,.8]:
    l=global_links(len(fs),es,th);f,_=add_boxes(fs,l);rec('global_linear',th,l,f)
   for beta in [.05,.2]:
    for name,g in [('local',False),('group',True)]:
     l,f,m=solve(es,len(fs),beta*len(fs),beta*n,g);rec(name,beta,l,f,m)
     l,f,m=solve_weighted(es,fs,beta,g);rec('weighted_'+name,beta,l,f,m)
  print('completed',held,flush=True)
 save(out/'per_trial.csv',rows);save(out/'solver.csv',solver);ag=[]
 for method,op in sorted(set((r['method'],r['operating']) for r in rows)):
  v=[r for r in rows if r['method']==method and r['operating']==op];z={k:sum(r[k] for r in v) for k in ['tp','fp','fn','idtp','idfp','idfn','pair_tp','pair_fp','correct_observation_pairs','wrong_observation_pairs','added','links']}
  ag.append(dict(method=method,operating=op,trials=len(v),**z,idf1=2*z['idtp']/max(1,2*z['idtp']+z['idfp']+z['idfn'])))
 save(out/'aggregate.csv',ag);(out/'manifest.json').write_text(json.dumps(dict(scope='exploratory development-only; controlled GT-derived fragments; no confirmation stations or MOT20 used',stations=['00','02','06'],trials=len(rows),seeds=SEEDS,seconds=round(time.monotonic()-start,2),solver_status=dict(Counter(r['status'] for r in solver))),indent=2));print('DONE',len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.rail_root,a.output)
