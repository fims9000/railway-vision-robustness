"""Fixed-input selective gap repair: geometry, spectral fits and weak proposals.
Controlled railway experiment and scene-disjoint reanalysis of actual MOT17.
No modification to source tracker observations or identity labels.
"""
import argparse,json,sys,time,tempfile,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.interpolate import PchipInterpolator,CubicHermiteSpline
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'selective_recovery_preserve'))
from preserve_ids import whole_tracks
from real_transfer import train,track,ByteTrackTracker,OCSORTTracker,download_dataset,load_mot_file,write,metrics_row,evaluate_mot_sequences
from benchmark import load,simulate,edge_candidates,score,global_links,pred_rows,iou,save
from sklearn.metrics import brier_score_loss

METHODS=['hold','linear','velocity','hermite','pchip','poly2','dct','gp','median','proposal','blend','adaptive']
GEOM=METHODS[:9]
TH=np.r_[np.arange(0.,1.001,.05),1.01].round(4)
BUDGETS=(.005,.01,.02)
SEEDS=(101,211,307)
CONDITIONS=('light','medium','heavy')
RAIL_FIT={'00','02'};RAIL_TUNE={'06'};RAIL_TEST={'01','03','04'}
MOT_FIT={'02','04','05'};MOT_TUNE={'09'};MOT_TEST={'10','11','13'}
MAX_GAP=9
PRIMARY=.01

def group(a):
    d=defaultdict(list)
    for r in a:d[int(r[0])].append(r)
    return {t:np.asarray(v) for t,v in d.items()}

def to_state(b):
    b=np.asarray(b);return np.c_[b[:,:2]+b[:,2:]/2,np.log(np.maximum(b[:,2:],1e-3))]
def to_box(z):
    z=np.asarray(z);sz=np.exp(np.clip(z[2:],-4,10));return np.r_[z[:2]-sz/2,sz]
def fit_velocity(t,z):
    t=t-t.mean();return (t[:,None]*z).sum(0)/max((t*t).sum(),1e-8)
def reconstruct(left,right,t):
    # Local time normalized to the missing interval; center/log-width/log-height.
    a,b=left[-1],right[0];dt=b[0]-a[0];u=(t-a[0])/dt
    l=to_state(left[:,1:]);r=to_state(right[:,1:]);z0=l[-1];z1=r[0];scale=np.r_[np.exp((z0[2:]+z1[2:])/2),1.,1.]
    y=np.vstack([l,r]);times=np.r_[left[:,0],right[:,0]];x=(times-a[0])/dt;linear=(1-u)*z0+u*z1
    v0=fit_velocity(left[:,0],l)*dt;v1=fit_velocity(right[:,0],r)*dt
    if len(left)<2:v0=z1-z0
    if len(right)<2:v1=z1-z0
    v0=np.clip(v0,-3*scale,3*scale);v1=np.clip(v1,-3*scale,3*scale)
    pred={'hold':z0 if u<=.5 else z1,'linear':linear,'velocity':(1-u)*(z0+u*v0)+u*(z1-(1-u)*v1),
          'hermite':CubicHermiteSpline([0.,1.],np.stack([z0,z1]),np.stack([v0,v1]),axis=0)(u),
          'pchip':PchipInterpolator(x,y,axis=0)(u)}
    # Fit deviations from the line through both visible endpoints. Ridge
    # shrinkage prevents a large extrapolation from a short/noisy context.
    baseline=(1-x[:,None])*z0+x[:,None]*z1;res=(y-baseline)/scale
    X=(x*(x-1))[:,None];coef=np.linalg.solve(X.T@X+np.eye(1)*.15,X.T@res)
    pred['poly2']=linear+scale*(u*(u-1)*coef[0])
    # Low-frequency cosine basis over the whole observed local window.
    lo=x.min();hi=x.max();xx=(x-lo)/max(hi-lo,1e-8);uu=(u-lo)/max(hi-lo,1e-8)
    A=np.cos(np.pi*xx[:,None]*np.arange(4));az=np.cos(np.pi*uu*np.arange(4))
    # Fourier/cosine regression on residuals (regularized, nonperiodic interval).
    coef=np.linalg.solve(A.T@A+np.diag([.25,.25,1.,2.]),A.T@res)
    pred['dct']=linear+scale*(az@coef)
    # GP regression of residual, fixed RBF length scale and noise; no test tuning.
    K=np.exp(-.5*((x[:,None]-x[None,:])/.6)**2)+np.eye(len(x))*.15
    ku=np.exp(-.5*((x-u)/.6)**2);pred['gp']=linear+scale*(ku@np.linalg.solve(K,res))
    for k in pred:pred[k]=linear+np.clip((pred[k]-linear)/scale,-1.5,1.5)*scale
    pred['median']=np.median(np.stack(list(pred.values())),axis=0)
    return {k:to_box(v) for k,v in pred.items()}

def remaining_gt(gt,base):
    gg=group(gt);bb=group(base);unmatched={};base_tp=0
    for t,g in gg.items():
        p=bb.get(t,np.empty((0,6)));used=set()
        if len(p):
            sim=iou(g[:,2:6],p[:,2:6]);ok=sim>=.5;ii,jj=linear_sum_assignment(-ok.astype(float)*(1000+sim))
            used={int(i) for i,j in zip(ii,jj) if ok[i,j]}
        base_tp+=len(used);unmatched[t]=np.asarray([r[2:6] for i,r in enumerate(g) if i not in used]).reshape(-1,4)
    return unmatched,base_tp

def build(base,proposals):
    occupied=group(base);cases=[]
    for ident in sorted(set(base[:,1])):
        x=base[base[:,1]==ident];x=x[np.argsort(x[:,0])]
        # Contiguous support on each side, max 4 observations. Never cross
        # another existing gap while estimating endpoint motion.
        runs=np.split(x,np.where(np.diff(x[:,0])!=1)[0]+1)
        for left,right in zip(runs,runs[1:]):
            dt=int(right[0,0]-left[-1,0])
            if dt<2 or dt>MAX_GAP:continue
            l=left[-4:,[0,2,3,4,5]];r=right[:4,[0,2,3,4,5]]
            # numpy advanced indexing gives rows x columns here.
            for t in range(int(l[-1,0])+1,int(r[0,0])):
                geom=reconstruct(l,r,t);lin=geom['linear'];med=geom['median']
                s=proposals.get(t,np.empty((0,5)));bb=occupied.get(t,np.empty((0,6)))[:,2:6]
                if len(s):
                    valid=(np.max(iou(s[:,:4],bb),axis=1,initial=0)<.5)&(iou(s[:,:4],lin)[:,0]>=.1)
                    s=s[valid]
                # Shared detector-supported alternative; raw score transformed
                # only by clipping / sigmoid for nonprobabilistic detector scores.
                if len(s):
                    p=np.clip(s[:,4],0,1);a=iou(s[:,:4],lin)[:,0];b=iou(s[:,:4],med)[:,0]
                    j=int(np.argmax(.45*a+.35*b+.20*p));raw=s[j,:4];geom['proposal']=raw;geom['blend']=(lin+raw)/2
                else:
                    geom['proposal']=lin;geom['blend']=lin
                # Common features, same verifier for all geometry methods.
                allgeom=np.stack([geom[k] for k in GEOM])
                spread=float(np.mean(1-iou(allgeom,lin)[:,0]));u=(t-l[-1,0])/dt
                c=dict(t=t,id=int(ident),boxes={},feat={})
                for k,box in geom.items():
                    if not np.isfinite(box).all() or np.any(box[2:]<=0):continue
                    if np.max(iou(box,bb),initial=0)>=.5:continue
                    a=iou(box,s[:,:4])[0] if len(s) else np.empty(0)
                    j=int(np.argmax(a)) if len(a) else 0
                    support=float(a[j]) if len(a) else 0.;conf=float(np.clip(s[j,4],0,1)) if len(a) else 0.
                    agreement=float(np.mean(iou(box,allgeom)))
                    # Center alignment, uncertainty among local models, size,
                    # raw detection evidence, crowding and temporal context.
                    z=[dt/MAX_GAP,u,4*u*(1-u),math.log(max(box[2]*box[3],1)),math.log(max(box[2]/box[3],1e-6)),min(len(l),4)/4,min(len(r),4)/4,spread,agreement,float(iou(box,lin)[0,0]),support,conf,support*conf,float(np.max(iou(box,bb),initial=0)),min(len(s),10)/10,float(k=='proposal'),float(k=='blend')]
                    c['boxes'][k]=box;c['feat'][k]=z
                if c['boxes']:cases.append(c)
    return cases

def simulate_proposals(gt,base,condition,seed):
    # Candidate generator is deliberately separate from the mask generator.
    # This is a declared synthetic detector model on real annotated geometry,
    # not a measured confidence distribution of YOLO.
    rng=np.random.default_rng(seed+100003);out=defaultdict(list)
    keep={'light':.80,'medium':.65,'heavy':.50}[condition]
    noise={'light':.07,'medium':.12,'heavy':.18}[condition]
    for r in gt:
        t=int(r[0]);b=r[2:6].copy()
        if rng.random()<keep:
            center=b[:2]+b[2:]/2+rng.normal(0,noise,2)*b[2:]
            sz=b[2:]*np.exp(rng.normal(0,noise,2));p=np.r_[center-sz/2,sz]
            out[t].append([*p,float(rng.beta(2.2,3.8))])
        # Plausible shifted background/clutter proposals. Some overlap true
        # objects, so proposal support is intentionally imperfect.
        if rng.random()<.45:
            bb=b.copy();bb[:2]+=rng.normal(0,.6,2)*b[2:]
            out[t].append([*bb,float(rng.beta(1.7,4.2))])
    return {t:np.asarray(v).reshape(-1,5) for t,v in out.items()}

def actual_proposals(seq):
    det=load_mot_file(seq/'det'/'det.txt');out={}
    for t,d in det.items():
        valid=(d.boxes[:,2:]>0).all(axis=1)&np.isfinite(d.boxes).all(axis=1)&np.isfinite(d.confidences)
        b=d.boxes[valid];q=d.confidences[valid].copy()
        if len(q) and (q.min()<0 or q.max()>1):q=expit(q)
        out[int(t)]=np.c_[b,q]
    return out

def bundle(domain,scene,station,role,condition,seed,gt,base,props):
    cases=build(base,props);unmatched,tp=remaining_gt(gt,base)
    return dict(domain=domain,scene=scene,station=station,role=role,condition=condition,seed=seed,gt=gt,base=base,cases=cases,unmatched=unmatched,base_tp=tp)

def learn(bundles):
    X=[];y=[]
    for b in bundles:
        if b['role']!='fit':continue
        for c in b['cases']:
            g=b['unmatched'].get(c['t'],np.empty((0,4)))
            for k,box in c['boxes'].items():
                X.append(c['feat'][k]);y.append(int(np.max(iou(box,g),initial=0)>=.5))
    assert len(set(y))==2,Counter(y)
    m=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=0)).fit(X,y)
    return m,dict(train_candidates=len(y),positive=sum(y))

def ranked(bundle,method,model):
    entries=[]
    for i,c in enumerate(bundle['cases']):
        ks=list(c['boxes']);p=model.predict_proba([c['feat'][k] for k in ks])[:,1]
        if method=='adaptive':j=int(np.argmax(p))
        elif method in ks:j=ks.index(method)
        else:continue
        k=ks[j];entries.append((float(p[j]),i,c['t'],c['id'],c['boxes'][k],k))
    # One box per track and time; all methods share duplicate rejection.
    out=[];frames=defaultdict(list)
    for e in sorted(entries,key=lambda r:(-r[0],r[2],r[3],r[1])):
        _,_,t,ident,box,_=e
        if np.max(iou(box,frames[t]),initial=0)>=.5:continue
        out.append(e);frames[t].append(box)
    return out

def curve(bundle,entries):
    # Evaluate added boxes against the unmatched reference boxes of the fixed
    # baseline, exactly (incremental maximum-cardinality bipartite matching).
    # Scores are sorted; no ground truth in selection/ranking.
    links=defaultdict(list);owner=defaultdict(dict);tp=0
    counts=[(0,0)]
    for e in entries:
        t=e[2];box=e[4];g=bundle['unmatched'].get(t,np.empty((0,4)))
        hit=np.flatnonzero(iou(box,g)[0]>=.5).tolist();idx=len(links[t]);links[t].append(hit)
        def aug(i,seen):
            for j in links[t][i]:
                if j in seen:continue
                seen.add(j)
                if j not in owner[t] or aug(owner[t][j],seen):owner[t][j]=i;return True
            return False
        tp+=int(aug(idx,set()));counts.append((tp,len(counts)-tp))
    scores=np.array([e[0] for e in entries])
    rows={}
    for th in TH:
        k=int(np.sum(scores>=th));a,b=counts[k];rows[float(th)]=(a,b,k)
    return rows

def select_threshold(bundles,ranks,method,budget):
    ids=[i for i,b in enumerate(bundles) if b['role']=='tune']
    n=sum(len(bundles[i]['base']) for i in ids);cap=int(budget*n)
    rr=[]
    for th in TH:
        vals=[ranks[i,method][1][float(th)] for i in ids];t,f,k=np.sum(vals,axis=0)
        if f<=cap:rr.append((int(t),-int(f),float(th),int(k)))
    t,neg,th,k=max(rr);return dict(threshold=th,dev_tp=t,dev_fp=-neg,dev_added=k,cap=cap,dev_base=n)

def make_predictions(base,entries,threshold):
    use=[e for e in entries if e[0]>=threshold]
    a=np.vstack([base,np.asarray([[e[2],e[3],*e[4]] for e in use]).reshape(-1,6)])
    assert len(set(map(tuple,a[:,:2])))==len(a)
    return a,use

def evaluate(domain,bundles,out,motroot=None):
    lm,trainmeta=learn(bundles);ranks={}
    for i,b in enumerate(bundles):
        for method in METHODS:
            r=ranked(b,method,lm);ranks[i,method]=(r,curve(b,r))
    chosen={str(v):{m:select_threshold(bundles,ranks,m,v) for m in METHODS} for v in BUDGETS}
    # Candidate method chosen by tuning data only; all held-out outcomes published.
    champion={str(v):max(METHODS,key=lambda m:(chosen[str(v)][m]['dev_tp'],-chosen[str(v)][m]['dev_fp'],-METHODS.index(m))) for v in BUDGETS}
    rows=[];curves=[]
    for i,b in enumerate(bundles):
        if b['role']=='fit':continue
        n=len(b['base']);base_tp=b['base_tp']
        for m in METHODS:
            for th,(tp,fp,k) in ranks[i,m][1].items():
                curves.append(dict(domain=domain,scene=b['scene'],station=b['station'],role=b['role'],condition=b['condition'],seed=b['seed'],method=m,threshold=th,base=n,added_tp=tp,added_fp=fp,added=k,base_tp=base_tp,gt=len(b['gt'])))
            for budget in BUDGETS:
                th=chosen[str(budget)][m]['threshold'];tp,fp,k=ranks[i,m][1][th]
                rows.append(dict(domain=domain,scene=b['scene'],station=b['station'],role=b['role'],condition=b['condition'],seed=b['seed'],method=m,budget=budget,threshold=th,base=n,added_tp=tp,added_fp=fp,added=k,base_tp=base_tp,gt=len(b['gt'])))
    ag=[]
    for role in ['tune','test']:
        for budget in BUDGETS:
            for m in METHODS:
                r=[x for x in rows if x['role']==role and x['budget']==budget and x['method']==m]
                z={k:sum(x[k] for x in r) for k in ['base','base_tp','gt','added_tp','added_fp','added']}
                ag.append(dict(domain=domain,role=role,budget=budget,method=m,trials=len(r),threshold=chosen[str(budget)][m]['threshold'],**z,recall=(z['base_tp']+z['added_tp'])/max(z['gt'],1),precision_added=z['added_tp']/max(z['added'],1)))
    # Official reference-style metrics only for actual trackers on the four/three
    # test scenes; no GT is read by the repair code.
    official=[]
    if motroot is not None:
        test=[(i,b) for i,b in enumerate(bundles) if b['role']=='test']
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);seqmap=td/'seqmap.txt';seqmap.write_text('name\n'+'\n'.join(b['scene'] for i,b in test)+'\n')
            configs=['original','linear','proposal','blend','adaptive',champion[str(PRIMARY)]]
            for m in dict.fromkeys(configs):
                for i,b in test:
                    pred=b['base'] if m=='original' else make_predictions(b['base'],ranks[i,m][0],chosen[str(PRIMARY)][m]['threshold'])[0]
                    write(td/m/(b['scene']+'.txt'),pred)
                res=evaluate_mot_sequences(gt_dir=motroot,tracker_dir=td/m,seqmap=seqmap,metrics=['CLEAR','HOTA','Identity'],class_config='mot17')
                official.extend(metrics_row(m,domain,z) for z in [*res.sequences.values(),res.aggregate])
    # Descriptive held-out common-threshold frontier; not used for choosing a model.
    frontier=[]
    testids=[i for i,b in enumerate(bundles) if b['role']=='test']
    for budget in BUDGETS:
        m=champion[str(budget)];r=next(x for x in ag if x['role']=='test' and x['budget']==budget and x['method']==m)
        best={}
        for base_m in ['linear','proposal','blend']:
            valid=[]
            for th in TH:
                z=np.sum([ranks[i,base_m][1][float(th)] for i in testids],axis=0)
                if z[1]<=r['added_fp']:valid.append((int(z[0]),-int(z[1]),float(th)))
            t,f,th=max(valid);best[base_m]=dict(tp=t,fp=-f,threshold=th)
        frontier.append(dict(domain=domain,budget=budget,chosen=m,heldout_tp=r['added_tp'],heldout_fp=r['added_fp'],best_at_no_more_fp=best))
    folder=out/domain;folder.mkdir(parents=True,exist_ok=True)
    save(folder/'selected_per_trial.csv',rows);save(folder/'threshold_curves.csv',curves);save(folder/'aggregate.csv',ag)
    if official:save(folder/'official_metrics.csv',official)
    summary=dict(domain=domain,train=trainmeta,champion=champion,operating_points=chosen,frontier=frontier,primary_test=[r for r in ag if r['role']=='test' and r['budget']==PRIMARY],official_combined=[r for r in official if r['sequence']=='COMBINED'],cases=sum(len(b['cases']) for b in bundles),roles=dict(Counter(b['role'] for b in bundles)))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2));print('SUMMARY',json.dumps(summary),flush=True)
    return summary

def role(s,fit,tune,test):
    if s in fit:return 'fit'
    if s in tune:return 'tune'
    assert s in test;return 'test'

def main(rail,mot,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);lm,bm=train(rail);data=[]
    for p in sorted((rail/'anno'/'mot').glob('*.gt')):
        scene=p.stem;s=scene.split('-')[1];gt=load(p)
        for c in CONDITIONS:
            for seed in SEEDS:
                fs,_,_=simulate(gt,c,seed);es=edge_candidates(fs);score(es,lm,bm);links=global_links(len(fs),es,.65);base,_=pred_rows(fs,links)
                props=simulate_proposals(gt,base,c,seed)
                data.append(bundle('rail_controlled',scene,s,role(s,RAIL_FIT,RAIL_TUNE,RAIL_TEST),c,seed,gt,base,props))
        print('rail',scene,flush=True)
    summaries=[evaluate('rail_controlled',data,out)]
    download_dataset(name='mot17',split='val',asset=['annotations','detections'],output=str(mot))
    root=mot/'mot17'/'val';seqs=sorted(p for p in root.glob('MOT17-*-FRCNN') if (p/'gt'/'gt.txt').is_file() and (p/'det'/'det.txt').is_file());assert len(seqs)==7
    for name,cls in [('ByteTrack',ByteTrackTracker),('OC-SORT',OCSORTTracker)]:
        data=[]
        for seq in seqs:
            s=seq.name.split('-')[1];a,_=track(seq,cls);gt=np.loadtxt(seq/'gt'/'gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]>0)&(gt[:,7]==1),:6]
            data.append(bundle(name,seq.name,s,role(s,MOT_FIT,MOT_TUNE,MOT_TEST),'actual',0,gt,a,actual_proposals(seq)))
            print('mot',name,seq.name,'cases',len(data[-1]['cases']),flush=True)
        summaries.append(evaluate(name,data,out,root))
    (out/'manifest.json').write_text(json.dumps(dict(scope='controlled simulated weak detections on railway annotations and scene-split exploratory real MOT17 reanalysis; not a new independent dataset or actual railway detector result',methods=METHODS,seeds=SEEDS,budgets=BUDGETS,primary=PRIMARY,seconds=round(time.monotonic()-start,2),domains=[s['domain'] for s in summaries]),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.mot_root,a.output)
