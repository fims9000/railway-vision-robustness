"""Station-held-out controlled gap recovery on RailEye3D annotations.
No raw/derived annotation rows are exported. No test GT is used by inference.
"""
import argparse,csv,json,math,time
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment as lsa
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
SEEDS=[11,23,37,53,71]
CONDITIONS={'light':(.08,3,.025,.035,1),'medium':(.13,5,.05,.07,2),'heavy':(.18,8,.08,.10,3)}
BUDGETS=[.02,.05,.1,.2]; THRESHOLDS=[.5,.65,.8,.9]; MAX_GAP=9
DATA_COMMIT='ce1b2cf8434712a28c1fc2757724687c52844cd6'

def iou(a,b):
 a=np.asarray(a).reshape(-1,4);b=np.asarray(b).reshape(-1,4)
 z=np.maximum(0,np.minimum(a[:,None,:2]+a[:,None,2:],b[None,:,:2]+b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
 return z/np.maximum(a[:,None,2:].prod(2)+b[None,:,2:].prod(2)-z,1e-12)
def groups(a):
 g=defaultdict(list)
 for r in a:g[int(r[0])].append(r)
 return {k:np.array(v) for k,v in g.items()}
def load(p):
 a=np.loadtxt(p,delimiter=',',ndmin=2);assert a.shape[1]>=7 and np.isfinite(a).all()
 a=a[a[:,6]>0,:6];assert len(a) and not np.any(a[:,0]%15) and (a[:,4:6]>0).all()
 a[:,0]/=15;assert len(set(map(tuple,a[:,:2])))==len(a)
 return a[np.lexsort((a[:,1],a[:,0]))]
def simulate(gt,c,seed):
 rng=np.random.default_rng(seed);drop,mg,sig,ssig,clutter=CONDITIONS[c];g=groups(gt);fs=[];ys=[]
 for identity in sorted(set(gt[:,1])):
  run=[];left=0
  def flush():
   if run:fs.append(np.array(run));ys.append(int(identity));run.clear()
  for r in gt[gt[:,1]==identity]:
   if left:left-=1;flush();continue
   if rng.random()<drop:left=int(rng.integers(1,mg+1))-1;flush();continue
   if run and (r[0]!=run[-1][0]+1 or rng.random()<.06):flush()
   b=r[2:].copy();ctr=b[:2]+b[2:]/2+rng.normal(0,sig,2)*b[2:];b[2:]*=np.exp(rng.normal(0,ssig,2));b[:2]=ctr-b[2:]/2
   run.append([r[0],*b])
  flush()
 source=[f for f in fs if len(f)>=2];made=0;target=math.ceil(len(gt)*clutter/100)
 for _ in range(target*20):
  if made>=target or not source:break
  f=source[int(rng.integers(len(source)))];a=f[:min(len(f),int(rng.integers(2,5)))].copy();a[:,1]+=rng.choice([-1,1])*rng.uniform(1,2.4)*np.median(a[:,3])
  if (a[:,1]<0).any() or any(np.max(iou(r[1:],g[int(r[0])][:,2:]),initial=0)>.1 for r in a):continue
  fs.append(a);ys.append(-1);made+=1
 order=rng.permutation(len(fs));return [fs[i] for i in order],np.array(ys)[order],made

def vel(a,end):
 a=a[-3:] if end else a[:3];t=a[:,0]-a[:,0].mean();c=a[:,1:3]+a[:,3:5]/2
 return (t[:,None]*c).sum(0)/max((t*t).sum(),1e-9)
def edge_candidates(fs):
 base=defaultdict(list);start=defaultdict(list)
 for i,f in enumerate(fs):
  start[int(f[0,0])].append(i)
  for r in f:base[int(r[0])].append(r[1:])
 ev=[vel(f,True) for f in fs];sv=[vel(f,False) for f in fs];edges=[]
 for i,f in enumerate(fs):
  t0=int(f[-1,0]);b0=f[-1,1:];c0=b0[:2]+b0[2:]/2
  for dt in range(1,MAX_GAP+1):
   for j in start[t0+dt]:
    h=fs[j];b1=h[0,1:];c1=b1[:2]+b1[2:]/2;scale=max(np.sqrt((b0[2]*b0[3]+b1[2]*b1[3])/2),1)
    d=np.linalg.norm(c1-c0)/scale;sh=np.abs(np.log(b1[2:]/b0[2:]))
    if d>3.5 or max(sh)>1.4:continue
    x=np.array([dt/MAX_GAP,d,*sh,np.linalg.norm(c1-c0-ev[i]*dt)/scale,np.linalg.norm(c0-c1+sv[j]*dt)/scale,np.linalg.norm(ev[i]-sv[j])*dt/scale,1/min(len(f),5),1/min(len(h),5),iou(b0,b1)[0,0]])
    fills=[]
    for t in range(t0+1,t0+dt):
     alpha=(t-t0)/dt;b=(1-alpha)*b0+alpha*b1;over=float(np.max(iou(b,base[t]),initial=0))
     if over>=.5:continue
     dis=np.linalg.norm(c0+ev[i]*(t-t0)-c1+sv[j]*(t0+dt-t))/scale
     fills.append((t,b,np.r_[x,alpha,over,dis]))
    edges.append({'i':i,'j':j,'x':x,'fills':fills})
 return edges

def pred_rows(fs,links=(),fills=()):
 par=list(range(len(fs)))
 def find(i):
  while par[i]!=i:par[i]=par[par[i]];i=par[i]
  return i
 for e in links:par[find(e['j'])]=find(e['i'])
 ids=[find(i)+1 for i in range(len(fs))];p=[[r[0],ids[i],*r[1:]] for i,f in enumerate(fs) for r in f]
 p.extend([t,ids[i],*b] for i,t,b in fills);a=np.array(p).reshape(-1,6)
 assert len(set(map(tuple,a[:,:2])))==len(a)
 return a,ids

def metrics(gt,p):
 gg=groups(gt);pg=groups(p);matched=defaultdict(set);tp=0;counts=Counter();n_pred=0
 # Only known annotated frames are scored; the same mask applies to every method.
 for t,g in gg.items():
  r=pg.get(t,np.empty((0,6)));n_pred+=len(r)
  if not len(r):continue
  sim=iou(g[:,2:],r[:,2:]);ok=sim>=.5;a,b=lsa(-ok.astype(float)*(1000+sim))
  for i,j in zip(a,b):
   if ok[i,j]:tp+=1;matched[t].add(int(g[i,1]))
  for i,j in np.argwhere(ok):counts[int(g[i,1]),int(r[j,1])]+=1
 gi=sorted(set(gt[:,1]));pi=sorted(set(p[:,1]));mat=np.zeros((len(gi),len(pi)));gi={v:i for i,v in enumerate(gi)};pi={v:i for i,v in enumerate(pi)}
 for (g,i),n in counts.items():mat[gi[g],pi[i]]=n
 idtp=int(mat[lsa(-mat)].sum()) if mat.size else 0
 return dict(tp=tp,fp=n_pred-tp,fn=len(gt)-tp,idtp=idtp,idfp=n_pred-idtp,idfn=len(gt)-idtp),matched

def labels(gt,fs,ys,es):
 g=groups(gt);_,matched=metrics(gt,pred_rows(fs)[0]);x=[];y=[];bx=[];by=[]
 for e in es:
  i,j=e['i'],e['j'];x.append(e['x']);y.append(int(ys[i]>0 and ys[i]==ys[j]))
  for t,b,z in e['fills']:
   if t not in g:continue
   a=g[t];a=a[[int(r[1]) not in matched[t] for r in a]];bx.append(z);by.append(int(np.max(iou(b,a[:,2:]),initial=0)>=.5))
 return x,y,bx,by
class Constant:
 def __init__(self,p):self.p=p
 def predict_proba(self,x):return np.tile([1-self.p,self.p],(len(x),1))
def fit(x,y):
 if len(set(y))<2:return Constant((sum(y)+1)/(len(y)+2))
 return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=0)).fit(x,y)
def score(es,lm,bm):
 if not es:return
 p=lm.predict_proba([e['x'] for e in es])[:,1];zs=[z for e in es for _,_,z in e['fills']];q=bm.predict_proba(zs)[:,1] if zs else np.array([]);k=0
 for e,v in zip(es,p):e['p']=float(v);n=len(e['fills']);e['q']=q[k:k+n];k+=n

def chain_risk(err):
 s=np.r_[0,np.cumsum(err)];return sum(min(1,s[j]-s[i]) for i in range(len(s)) for j in range(i+1,len(s)))
def global_links(n,es,th):
 if not n:return []
 m=np.zeros((n,n));lookup={}
 for e in es:
  if e['p']>=th and e['p']>.5:i,j=e['i'],e['j'];m[i,j]=2*e['p']-1;lookup[i,j]=e
 a,b=lsa(-m);return [lookup[i,j] for i,j in zip(a,b) if m[i,j]>0]
def base_boxes(fs):
 bb=defaultdict(list)
 for f in fs:
  for r in f:bb[int(r[0])].append(r[1:])
 return bb
def add_boxes(fs,links,th=0):
 bb=base_boxes(fs);candidates=[]
 for e in links:
  for (t,b,_),p in zip(e['fills'],e['q']):
   if p>=th:candidates.append((float(p),e['i'],e['j'],t,b))
 out=[];risk=0
 for p,i,j,t,b in sorted(candidates,key=lambda x:(-x[0],x[1],x[2],x[3])):
  if np.max(iou(b,bb[t]),initial=0)>=.5:continue
  out.append((i,t,b));bb[t].append(b);risk+=1-p
 return out,risk

def selective(fs,es,bid,bfp,group=True,select=True):
 heads=list(range(len(fs)));chains={i:[i] for i in heads};errs={i:[] for i in heads};used_out=set();used_in=set();links=[];fills=[];ri=rf=0.;bb=base_boxes(fs)
 def pri(e):
  q=e['q'][e['q']>=.5] if select else e['q'];return (e['p']+q.sum())/(2-e['p']+(1-q).sum())
 for e in sorted((e for e in es if e['p']>.5),key=lambda e:(-pri(e),e['i'],e['j'])):
  i,j=e['i'],e['j'];a,b=heads[i],heads[j]
  if i in used_out or j in used_in or a==b:continue
  new=errs[a]+[1-e['p']]+errs[b];inc=chain_risk(new)-chain_risk(errs[a])-chain_risk(errs[b]) if group else 1-e['p']
  if ri+inc>bid+1e-9:continue
  for k in sorted(range(len(e['q'])),key=lambda k:(-e['q'][k],k)):
   p=float(e['q'][k]);t,box,_=e['fills'][k]
   if (select and p<.5) or rf+1-p>bfp+1e-9 or np.max(iou(box,bb[t]),initial=0)>=.5:continue
   rf+=1-p;fills.append((i,t,box));bb[t].append(box)
  links.append(e);ri+=inc;used_out.add(i);used_in.add(j);chains[a]+=chains.pop(b);errs[a]=new;errs.pop(b)
  for k in chains[a]:heads[k]=a
 return links,fills,ri,rf

def evaluate(gt,fs,ys,links,fills):
 p,ids=pred_rows(fs,links,fills);m,_=metrics(gt,p);ct=Counter(ys[ys>0]);total=sum(n*(n-1)//2 for n in ct.values());g=defaultdict(list)
 for i,y in zip(ids,ys):g[i].append(y)
 tp=fp=0
 for a in g.values():
  good=sum(n*(n-1)//2 for n in Counter(y for y in a if y>0).values());tp+=good;fp+=len(a)*(len(a)-1)//2-good
 return dict(m,pair_tp=tp,pair_fp=fp,pair_fn=total-tp,links=len(links),added=len(fills))

def save(path,rows):
 with path.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(root,out,seeds,partial):
 start=time.monotonic();files=sorted((root/'anno'/'mot').glob('*.gt'));scenes={p.stem:load(p) for p in files};station=lambda s:s.split('-')[1];stations=sorted(set(map(station,scenes)))
 assert len(stations)>=3 and (partial or (len(files)==10 and len(stations)==6));out.mkdir(parents=True,exist_ok=True);data=[];rows=[];folds=[];cal=[]
 for s,gt in scenes.items():
  for c in CONDITIONS:
   for seed in seeds:
    fs,ys,made=simulate(gt,c,seed);es=edge_candidates(fs);data.append((s,c,seed,gt,fs,ys,es,made,labels(gt,fs,ys,es)))
 for held in stations:
  train=[d for d in data if station(d[0])!=held];test=[d for d in data if station(d[0])==held];x,y,bx,by=[sum((d[-1][k] for d in train),[]) for k in range(4)];lm,bm=fit(x,y),fit(bx,by);folds.append(dict(held_station=held,train_stations=' '.join(s for s in stations if s!=held),train_edges=len(y),positive_edges=sum(y),train_boxes=len(by),positive_boxes=sum(by)))
  for s,c,seed,gt,fs,ys,es,made,lab in test:
   score(es,lm,bm);n=sum(len(f) for f in fs)
   if es:cal.append(dict(scene=s,condition=c,seed=seed,kind='link',n=len(es),brier_sum=float(np.sum((np.array([e['p'] for e in es])-lab[1])**2))))
   valid=set(gt[:,0]);q=[float(q) for e in es for (t,_,_),q in zip(e['fills'],e['q']) if t in valid]
   if q:cal.append(dict(scene=s,condition=c,seed=seed,kind='box',n=len(q),brier_sum=float(np.sum((np.array(q)-lab[3])**2))))
   def rec(method,op,l,f,ri=0,rf=0):rows.append(dict(scene=s,station=held,condition=c,seed=seed,method=method,operating=op,gt_boxes=len(gt),input_boxes=n,fragments=len(fs),clutter_fragments=made,estimated_id_risk=ri,estimated_fp_risk=rf,**evaluate(gt,fs,ys,l,f)))
   rec('fragments',0,[],[])
   for th in THRESHOLDS:
    l=global_links(len(fs),es,th);rec('global_link',th,l,[]);f,rf=add_boxes(fs,l);rec('global_linear',th,l,f,rf=rf);f,rf=add_boxes(fs,l,th);rec('global_selective',th,l,f,rf=rf)
   for b in BUDGETS:
    for name,g,sel in [('local_risk',False,True),('group_all_boxes',True,False),('joint_group_risk',True,True)]:
     l,f,ri,rf=selective(fs,es,b*len(fs),b*n,g,sel);rec(name,b,l,f,ri,rf)
  print('completed station',held,flush=True)
 save(out/'per_trial.csv',rows);save(out/'folds.csv',folds);save(out/'calibration.csv',cal)
 ag=[];keys='tp fp fn idtp idfp idfn pair_tp pair_fp pair_fn links added'.split()
 for c in ['all',*CONDITIONS]:
  for method,op in sorted(set((r['method'],r['operating']) for r in rows)):
   rr=[r for r in rows if r['method']==method and r['operating']==op and (c=='all' or c==r['condition'])];z={k:sum(r[k] for r in rr) for k in keys};ag.append(dict(condition=c,method=method,operating=op,trials=len(rr),**z,recall=z['tp']/max(1,z['tp']+z['fn']),precision=z['tp']/max(1,z['tp']+z['fp']),idf1=2*z['idtp']/max(1,2*z['idtp']+z['idfp']+z['idfn']),pair_f1=2*z['pair_tp']/max(1,2*z['pair_tp']+z['pair_fp']+z['pair_fn'])))
 save(out/'aggregate.csv',ag);manifest=dict(scope='controlled corruption of real annotations, not actual detector/tracker evaluation',data_commit=DATA_COMMIT,stations=stations,sequences={s:dict(boxes=len(g),frames=len(set(g[:,0]))) for s,g in scenes.items()},partial=len(files)!=10,seeds=seeds,conditions=CONDITIONS,budgets=BUDGETS,thresholds=THRESHOLDS,max_gap=MAX_GAP,metric_iou=.5,trial_count=len(rows),seconds=round(time.monotonic()-start,2));(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=SEEDS);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();run(a.rail_root,a.output,a.seeds,a.allow_partial)
