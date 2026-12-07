"""Recover discarded detector proposals with coherent two-sided track evidence.
Fixed candidates; no changes to base tracking. Scene-disjoint exploratory protocol.
"""
import argparse,json,sys,time,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repair_raw_baseline'))
from raw import bundle as raw_bundle
from recovery import (group,remaining_gt,role,RAIL_FIT,RAIL_TUNE,RAIL_TEST,MOT_FIT,MOT_TUNE,MOT_TEST,
    load,simulate,edge_candidates,score,global_links,pred_rows,simulate_proposals,actual_proposals,train,track,ByteTrackTracker,OCSORTTracker,
    CONDITIONS,BUDGETS,iou,save,download_dataset,to_state,to_box,fit_velocity)
SEEDS=(401,503,607)
GRID=np.r_[np.arange(0.,1.001,.01),1.01].round(4)
PRIMARY=.01
METHODS=['raw','single_rule','independent_rule','coherent_rule','spatial_lr','independent_lr','coherent_lr','independent_gb','coherent_gb']
# All learned models see the same training proposals. Independent and coherent
# models differ only by whether same-identity bridge evidence is available.
SPATIAL=[0,1,2,3,4]
INDEPENDENT=list(range(13))
COHERENT=list(range(17))
HORIZON=4

def anchors(base):
    out=defaultdict(list)
    for ident in sorted(set(base[:,1])):
        x=base[base[:,1]==ident];x=x[np.argsort(x[:,0])]
        z=to_state(x[:,2:6]);times=x[:,0].astype(int)
        # Only nearest available observation on a given side. Extrapolate at
        # most HORIZON frames; use actual time interval in the velocity fit.
        for j,t in enumerate(times):
            maxleft=max(t-HORIZON, int(times[j-1])+1) if j else max(0,t-HORIZON)
            maxright=min(t+HORIZON,int(times[j+1])-1) if j+1<len(times) else t+HORIZON
            for s,ks in [(-1,range(maxleft,t)),(1,range(t+1,maxright+1))]:
                # For forecast into the past use future-side context;
                # for forecast forward use past-side context.
                if s<0:k0=j;k1=min(j+3,len(x))
                else:k0=max(0,j-2);k1=j+1
                vv=fit_velocity(times[k0:k1].astype(float),z[k0:k1])
                scale=np.r_[np.exp(z[j,2:]),1.,1.]
                for q in ks:
                    dt=q-t;delta=np.clip(vv*dt/scale,-1.5,1.5)*scale
                    out[q].append((int(ident),s,abs(dt),x[j,2:6],to_box(z[j]+delta)))
    return out

def features(base,props,entries):
    g=group(base);a=anchors(base);byframe=defaultdict(list)
    for i,e in enumerate(entries):byframe[e[2]].append((i,e))
    X=np.zeros((len(entries),17))
    for t,items in byframe.items():
        boxes=np.array([e[4] for _,e in items]);q=np.array([e[0] for _,e in items]);n=len(boxes)
        bb=g.get(t,np.empty((0,6)))[:,2:6]
        feat=[q,np.log(np.maximum(boxes[:,2]*boxes[:,3],1)),np.log(np.maximum(boxes[:,2]/boxes[:,3],1e-6)),np.max(iou(boxes,bb),axis=1,initial=0),np.full(n,np.log1p(len(items)))]
        info=a[t];ids=sorted(set(e[0] for e in info));idmap={v:i for i,v in enumerate(ids)}
        L=np.zeros((n,len(ids)));R=np.zeros_like(L);G=np.zeros_like(L);held={}
        for ident,s,dt,actual,pred in info:
            # Decay because distant anchors are less informative. Both hold
            # and velocity forecasts compete within each side.
            v=np.maximum(.85*iou(boxes,actual)[:,0],iou(boxes,pred)[:,0])*math.exp(-.12*(dt-1))
            j=idmap[ident]
            if s==1:L[:,j]=np.maximum(L[:,j],v)
            else:R[:,j]=np.maximum(R[:,j],v)
            held[ident,s]=(dt,actual)
        for ident in ids:
            if (ident,1) in held and (ident,-1) in held:
                d0,b0=held[ident,1];d1,b1=held[ident,-1]
                b=(d1*b0+d0*b1)/(d0+d1);G[:,idmap[ident]]=iou(boxes,b)[:,0]
        left=np.max(L,axis=1,initial=0);right=np.max(R,axis=1,initial=0)
        independent=np.minimum(left,right);coherent=np.max(np.minimum(L,R),axis=1,initial=0)
        assert np.all(coherent<=independent+1e-12)
        bridge=np.max(G,axis=1,initial=0);contradiction=independent-coherent
        # Independent evidence from surrounding raw detections, including
        # persistent clutter; no ground-truth identities enter this step.
        supports=[]
        for dt in [-2,-1,1,2]:
            p=props.get(t+dt,np.empty((0,5)))
            supports.append(np.max(iou(boxes,p[:,:4])*(.5+.5*p[:,4])[None,:],axis=1,initial=0))
        w0,w1,w2,w3=supports
        feat.extend([left,right,independent,np.maximum(left,right),w0,w1,w2,w3,coherent,contradiction,bridge,coherent*bridge])
        X[[i for i,_ in items]]=np.stack(feat,axis=1)
    return X

def simulate_persistent(gt,base,condition,seed):
    props=simulate_proposals(gt,base,condition,seed)
    # Persistent background-like clusters (e.g. poles): generate correlated
    # false proposal paths as well as the frame-independent clutter of v1.
    rng=np.random.default_rng(seed+700001);extra=defaultdict(list)
    for ident in sorted(set(gt[:,1])):
        rows=gt[gt[:,1]==ident];rows=rows[np.argsort(rows[:,0])]
        if len(rows)<3 or rng.random()>.8:continue
        stride=3;phase=int(rng.integers(0,3));offset=rng.normal(0,1,2);offset[0]+=rng.choice([-1,1])*1.15
        score0=float(rng.beta(2.2,3.8))
        for r in rows:
            if rng.random()<.20:continue
            t=int(r[0]);b=r[2:6].copy();b[:2]+=(offset+rng.normal(0,.045,2))*b[2:]
            p=float(np.clip(score0+rng.normal(0,.06),0,1))
            extra[t].append([*b,p])
    for t,v in extra.items():props[t]=np.vstack([props.get(t,np.empty((0,5))),np.asarray(v)])
    return props

def bundle(domain,scene,station,role,condition,seed,gt,base,props):
    b=raw_bundle(domain,scene,station,role,condition,seed,gt,base,props)
    b['X']=features(base,props,b['entries'])
    b['y']=np.array([int(np.max(iou(e[4],b['unmatched'].get(e[2],np.empty((0,4)))),initial=0)>=.5) for e in b['entries']])
    return b

def fit(data):
    train=[b for b in data if b['role']=='fit']
    X=np.vstack([b['X'] for b in train]);y=np.concatenate([b['y'] for b in train]);assert len(set(y))==2
    models={}
    for name,cols in [('spatial_lr',SPATIAL),('independent_lr',INDEPENDENT),('coherent_lr',COHERENT),('independent_gb',INDEPENDENT),('coherent_gb',COHERENT)]:
        if name.endswith('_lr'):m=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=0))
        else:m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1.,random_state=0)
        m.fit(X[:,cols],y);models[name]=(m,cols)
    return models,dict(n=len(y),positive=int(y.sum()))

def predictions(b,models,name):
    X=b['X']
    if not len(X):return np.array([])
    if name=='raw':return X[:,0]
    if name=='single_rule':return X[:,0]*(.4+.6*X[:,8])
    if name=='independent_rule':return X[:,0]*(.4+.6*(.5*X[:,8]+.5*X[:,7]))
    if name=='coherent_rule':return X[:,0]*(.4+.6*(.5*X[:,8]+.5*X[:,13]))
    m,cols=models[name];return m.predict_proba(X[:,cols])[:,1]

def prefix(b,score):
    # Same immutable candidate boxes for all methods. No method-specific NMS.
    order=np.argsort(-score,kind='stable')
    links=defaultdict(list);owner=defaultdict(dict);tp=0
    vals=[(0,0)]
    for k in order:
        e=b['entries'][k];t=e[2];box=e[4];g=b['unmatched'].get(t,np.empty((0,4)))
        hit=np.flatnonzero(iou(box,g)[0]>=.5).tolist();idx=len(links[t]);links[t].append(hit)
        def aug(i,seen):
            for j in links[t][i]:
                if j in seen:continue
                seen.add(j)
                if j not in owner[t] or aug(owner[t][j],seen):owner[t][j]=i;return True
            return False
        tp+=int(aug(idx,set()));vals.append((tp,len(vals)-tp))
    return score[order],np.asarray(vals,dtype=int)

def aggregate_curve(data,curves,method,which):
    ids=[i for i,b in enumerate(data) if b['role']==which]
    # At every possible common threshold, exact pooled matches on identical
    # per-frame candidate universes; include all ties, no post-hoc per-scene tuning.
    pairs=[curves[i,method] for i in ids];n=sum(len(s) for s,v in pairs)
    if not n:return np.array([[1.01,0,0]],float)
    delta=np.vstack([np.diff(v,axis=0) for s,v in pairs if len(s)]);scores=np.concatenate([s for s,v in pairs if len(s)])
    order=np.argsort(-scores,kind='stable');scores=scores[order];v=np.cumsum(delta[order],axis=0)
    last=np.r_[np.flatnonzero(np.diff(scores)!=0),len(scores)-1]
    return np.vstack([[1.01,0,0],np.c_[scores[last],v[last]]])

def pick(c,cap):
    valid=c[c[:,2]<=cap];idx=np.lexsort((-valid[:,0],valid[:,2],-valid[:,1]))[0]
    return tuple(map(float,valid[idx]))

def summarize(data,curves,method,budget,th,which):
    rr=[]
    for i,b in enumerate(data):
        if b['role']!=which:continue
        scores,counts=curves[i,method];k=int(np.sum(scores>=th));tp,fp=map(int,counts[k])
        rr.append(dict(domain=b['domain'],scene=b['scene'],station=b['station'],role=which,condition=b['condition'],seed=b['seed'],method=method,budget=budget,threshold=th,base=len(b['base']),base_tp=b['base_tp'],gt=len(b['gt']),added_tp=tp,added_fp=fp,added=k))
    return rr

def evaluate(domain,data,out):
    start=time.monotonic();models,meta=fit(data);curves={}
    for i,b in enumerate(data):
        for name in METHODS:curves[i,name]=prefix(b,predictions(b,models,name))
    agg={(r,m):aggregate_curve(data,curves,m,r) for r in ['tune','test'] for m in METHODS}
    ndev=sum(len(b['base']) for b in data if b['role']=='tune');ntest=sum(len(b['base']) for b in data if b['role']=='test')
    rows=[];result=[];frontier=[];primary=None
    for budget in BUDGETS:
        cap=int(budget*ndev);captest=int(budget*ntest)
        dev={m:pick(agg['tune',m],cap) for m in METHODS}
        champion=max(METHODS,key=lambda m:(dev[m][1],-dev[m][2],-METHODS.index(m)))
        for m in METHODS:
            th,dt,df=dev[m]
            rr=summarize(data,curves,m,budget,th,'test');rows.extend(rr)
            z={k:sum(r[k] for r in rr) for k in ['base','base_tp','gt','added_tp','added_fp','added']}
            _,t,f=pick(agg['test',m],captest)
            atcap=dict(method=m,dev_threshold=th,dev_tp=int(dt),dev_fp=int(df),**z,descriptive_test_cap=captest,descriptive_tp=int(t),descriptive_fp=int(f))
            result.append(dict(budget=budget,champion=champion,**atcap))
        ch=next(r for r in result if r['budget']==budget and r['method']==champion);cap=ch['added_fp'];comp={}
        for m in METHODS:
            th,t,f=pick(agg['test',m],cap);comp[m]=dict(tp=int(t),fp=int(f),threshold=th)
        frontier.append(dict(budget=budget,selected=champion,tp=ch['added_tp'],fp=cap,comparators=comp))
    folder=out/domain;folder.mkdir(parents=True,exist_ok=True);save(folder/'per_trial.csv',rows);save(folder/'aggregate.csv',result)
    # Compact exact descriptive curves, no raw candidate data.
    cc=[]
    for r in ['tune','test']:
        for m in METHODS:
            c=agg[r,m]
            for budget in np.linspace(0,.05,101):
                n=ndev if r=='tune' else ntest;cap=int(n*budget);th,t,f=pick(c,cap)
                cc.append(dict(role=r,method=m,budget=float(budget),fp_cap=cap,threshold=th,tp=int(t),fp=int(f)))
    save(folder/'frontiers.csv',cc)
    summary=dict(domain=domain,training=meta,dev_observations=ndev,test_observations=ntest,cases=sum(len(b['entries']) for b in data),roles=dict(Counter(b['role'] for b in data)),results=result,frontier=frontier,seconds=round(time.monotonic()-start,2))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2));print('RESCUE_SUMMARY',json.dumps(summary),flush=True)

def main(rail,mot,out):
    lm,bm=train(rail);data=[]
    for p in sorted((rail/'anno'/'mot').glob('*.gt')):
        scene=p.stem;s=scene.split('-')[1];gt=load(p)
        for c in CONDITIONS:
            for seed in SEEDS:
                fs,_,_=simulate(gt,c,seed);es=edge_candidates(fs);score(es,lm,bm);links=global_links(len(fs),es,.65);base,_=pred_rows(fs,links)
                props=simulate_persistent(gt,base,c,seed)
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
            print('mot',name,seq.name,'proposals',len(data[-1]['entries']),flush=True)
        evaluate(name,data,out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.mot_root,a.output)
