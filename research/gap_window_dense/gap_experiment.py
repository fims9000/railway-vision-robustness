"""Gap-window coverage under a limited repair budget. Exploratory, not a held-out test."""
import argparse,csv,heapq,json,sys,time
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'selective_recovery_preserve'))
from preserve_ids import split_with_ids
from real_transfer import train,track,ByteTrackTracker,OCSORTTracker,download_dataset
from benchmark import load,simulate,SEEDS,CONDITIONS,edge_candidates,score,global_links,pred_rows,iou,save

FRACTIONS=tuple(i/20 for i in range(1,21))
DEV={'00','02','06'}

def triangular(n): return n*(n+1)//2

def make_candidates(edges):
    # A separate window universe for every eligible temporal gap.
    candidates=[]; groups=[]
    for e in edges:
        if not len(e['fills']):continue
        # edge features encode the full temporal gap as dt / MAX_GAP.
        dt=int(round(float(e['x'][0])*9))
        # Recover position from the alpha feature; do not infer duration from sparse candidates.
        idx=len(groups);L=dt-1;groups.append(L)
        for (t,b,z),q in zip(e['fills'],e['q']):
            if q<.5:continue
            r=int(round(float(z[len(e['x'])])*dt))
            assert 1<=r<=L
            candidates.append((idx,r,int(t),b,float(q),int(e['i'])))
    return candidates,groups

def selection(candidates,groups,base,k,method):
    # With calibrated q, max(q) over selected observations in a window
    # lower-bounds the probability that it is correctly covered, regardless of dependence.
    # Actual q are only scores. The greedy score is a surrogate, not a guarantee.
    states=[np.zeros((L+1,L+1)) for L in groups];version=[0]*len(groups)
    occupied=defaultdict(list)
    for r in base:occupied[int(r[0])].append(r[2:6])
    def value(c):
        g,r,t,b,q,i=c
        if method=='confidence':return q
        if method=='gap_length':return q*groups[g]
        if method=='center':return q*r*(groups[g]-r+1)
        a=states[g][:r,r-1:groups[g]]
        return float(np.maximum(0,q-a).sum())
    queue=[(-value(c),j,version[c[0]]) for j,c in enumerate(candidates)];heapq.heapify(queue)
    chosen=[]
    while queue and len(chosen)<k:
        v,j,ver=heapq.heappop(queue);c=candidates[j];g,r,t,b,q,i=c
        if method=='window' and ver!=version[g]:
            heapq.heappush(queue,(-value(c),j,version[g]));continue
        if np.max(iou(b,occupied[t]),initial=0)>=.5:continue
        if method=='window':
            a=states[g][:r,r-1:groups[g]]
            a[:]=np.maximum(a,q);version[g]+=1
        chosen.append(c);occupied[t].append(b)
    return chosen

def gap_stats(gt,p,hazard=None):
    g=defaultdict(list);pfr=defaultdict(list)
    for r in gt:g[int(r[0])].append(r)
    for r in p:pfr[int(r[0])].append(r)
    matched=set();tp=fp=0
    for t,rr in g.items():
        a=np.array(rr);b=np.array(pfr[t]).reshape(-1,6)
        if len(b):
            sim=iou(a[:,2:6],b[:,2:6]);ok=sim>=.5;i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
            for x,y in zip(i,j):
                if ok[x,y]:matched.add((t,int(a[x,1])));tp+=1
        fp+=len(b)
    fp-=tp
    # For MOT also count predictions on frames with no valid class-1 GT.
    # RailEye unlabeled frames are excluded to avoid treating absent annotations as negative.
    if hazard is None:fp+=sum(len(v) for t,v in pfr.items() if t not in g)
    groups=defaultdict(list)
    for t,i,*_ in gt:groups[int(i)].append(int(t))
    def summarize(mask):
        n=miss=loss=windows=episodes=long3=long5=longest=0
        for ident,ts in groups.items():
            run=[];last=None
            def flush():
                nonlocal n,miss,loss,windows,episodes,long3,long5,longest
                if not run:return
                episodes+=1;windows+=triangular(len(run));n+=len(run);lengths=[];k=0
                for t in run:
                    if (t,ident) not in matched:k+=1;miss+=1
                    elif k:lengths.append(k);k=0
                if k:lengths.append(k)
                loss+=sum(triangular(x) for x in lengths);longest+=max(lengths,default=0)
                long3+=sum(x>=3 for x in lengths);long5+=sum(x>=5 for x in lengths)
                run.clear()
            for t in sorted(ts):
                if mask is not None and (t,ident) not in mask:flush();last=None;continue
                if last is not None and t!=last+1:flush()
                run.append(t);last=t
            flush()
        return dict(n=n,miss=miss,window_loss=loss,windows=windows,episodes=episodes,long3=long3,long5=long5,longest_sum=longest)
    out=dict(tp=tp,fp=fp,fn=len(gt)-tp,**summarize(None))
    if hazard is not None:out.update({'zone_'+k:v for k,v in summarize(hazard).items()})
    return out

def safety_labels(rail,scene,gt):
    bdir=rail/'anno'/'unified'/'bboxes'/scene;pdir=rail/'anno'/'unified'/'params'/scene
    ids={(int(r[0]),int(r[1])):r[2:6] for r in gt}
    labels=set();seen=set()
    for f in sorted(bdir.glob('*.csv')):
        t=int(f.stem)//15
        with f.open() as h:b=list(csv.reader(h))
        with (pdir/f.name).open() as h:p=list(csv.reader(h))
        assert len(b)==len(p),(scene,f.name,len(b),len(p))
        for br,pr in zip(b,p):
            if not br:continue
            assert len(br)==6 and len(pr)==2 and pr[1] in ('True','False')
            x,y,X,Y=map(float,br[:4]);key=(t,int(br[5]))
            assert key not in seen and key in ids and np.allclose(ids[key],[x,y,X-x,Y-y]),(scene,key)
            seen.add(key)
            if pr[1]=='True':labels.add(key)
    assert seen==set(ids)
    return labels

def evaluate_variants(rows,domain,scene,condition,seed,gt,base,candidates,groups,predict,hazard=None):
    def rec(method,fraction,chosen,p):
        row=dict(domain=domain,scene=scene,condition=condition,seed=seed,method=method,fraction=fraction,eligible=len(candidates),added=len(chosen),estimated_fp=sum(1-c[4] for c in chosen),**gap_stats(gt,p,hazard))
        if hazard is None:row.update({'zone_'+k:0 for k in ['n','miss','window_loss','windows','episodes','long3','long5','longest_sum']})
        rows.append(row)
    rec('base',0.,[],base)
    # Each ranking is independent of budget. Evaluate prefixes of the full
    # accepted ordering; equivalent to a fresh deterministic run at each budget.
    for method in ['confidence','gap_length','center','window']:
        order=selection(candidates,groups,base,len(candidates),method)
        cache={}
        for f in FRACTIONS:
            k=min(int(np.ceil(f*len(candidates))),len(order))
            if k not in cache:
                chosen=order[:k]
                rec(method,f,chosen,predict(chosen))
                cache[k]=dict(rows[-1])
            else:rows.append(dict(cache[k],fraction=f))

def main(rail,mot,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);lm,bm=train(rail);rows=[];audit=[]
    for f in sorted((rail/'anno'/'mot').glob('*.gt')):
        scene=f.stem
        if scene.split('-')[1] not in DEV:continue
        gt=load(f);hz=safety_labels(rail,scene,gt);audit.append(dict(scene=scene,gt_boxes=len(gt),zone_boxes=len(hz)))
        for condition in CONDITIONS:
            for seed in SEEDS:
                fs,_,_=simulate(gt,condition,seed);es=edge_candidates(fs);score(es,lm,bm);links=global_links(len(fs),es,.65);base,_=pred_rows(fs,links)
                cand,groups=make_candidates(links)
                evaluate_variants(rows,'rail_controlled',scene,condition,seed,gt,base,cand,groups,lambda c:pred_rows(fs,links,[(x[5],x[2],x[3]) for x in c])[0],hz)
        print('rail',scene,flush=True)
    download_dataset(name='mot17',split='val',asset=['annotations','detections'],output=str(mot))
    seqs=sorted(p for p in (mot/'mot17'/'val').glob('MOT17-*-FRCNN') if (p/'gt'/'gt.txt').is_file() and (p/'det'/'det.txt').is_file());assert len(seqs)==7
    for name,cls in [('ByteTrack',ByteTrackTracker),('OC-SORT',OCSORTTracker)]:
        for s in seqs:
            a,_=track(s,cls);gt=np.loadtxt(s/'gt'/'gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]>0)&(gt[:,7]==1),:6]
            fs,parent=split_with_ids(a);es=edge_candidates(fs);es=[e for e in es if parent[e['i']]==parent[e['j']] and e['j']==e['i']+1];score(es,lm,bm);cand,groups=make_candidates(es)
            evaluate_variants(rows,name,s.name,'actual',0,gt,a,cand,groups,lambda c:np.vstack([a,np.asarray([[x[2],parent[x[5]],*x[3]] for x in c]).reshape(-1,6)]))
            print('mot',name,s.name,'candidates',len(cand),flush=True)
    save(out/'per_trial.csv',rows);save(out/'zone_audit.csv',audit)
    ag=[]
    keys=['eligible','added','estimated_fp','tp','fp','fn','n','miss','window_loss','windows','episodes','long3','long5','longest_sum','zone_n','zone_miss','zone_window_loss','zone_windows','zone_episodes','zone_long3','zone_long5','zone_longest_sum']
    for d in sorted(set(r['domain'] for r in rows)):
        for method,fraction in sorted(set((r['method'],r['fraction']) for r in rows)):
            v=[r for r in rows if r['domain']==d and r['method']==method and r['fraction']==fraction]
            ag.append(dict(domain=d,method=method,fraction=fraction,trials=len(v),**{k:sum(r[k] for r in v) for k in keys}))
    save(out/'aggregate.csv',ag)
    summary=dict(scope='exploratory reanalysis of previously inspected sources, fixed no tuning; custom IoU matching, not official MOT score; annotation-row alignment for zone assumed by dataset format and checked against MOT coordinates',rows=len(rows),seconds=round(time.monotonic()-start,2),zone_audit=audit,aggregate=ag)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({'scope':summary['scope'],'rows':summary['rows'],'seconds':summary['seconds'],'zone_audit':audit}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.mot_root,a.output)
