"""Frozen actual MRSI image experiment: exact phase shift vs equal-pass controls."""
import argparse,json,hashlib,time,re,zipfile
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import cv2,numpy as np,requests
from run_visual import Detector
from run_mrsi import CachedZip,read_label,select
from run_bounded_mrsi import parse_metro,pack
from run_motion import prefix,at,aggregate,pick,SHA
from audit_mrsi import RECORD
from fovea import run_views,build_sets,VIEWS,SIZE
from visual import iou
from scipy.optimize import linear_sum_assignment

METHODS=list(VIEWS)+[v+'_'+q for v in VIEWS[1:] for q in ['max','mean','agreement']]
BUDGETS=(0.,.01,.02)
def key(x):return hashlib.sha256(('phase-mrsi-v1:'+str(x)).encode()).hexdigest()

def freight(z,f):
    clips,audit,infos=select(z,f)
    out=[]
    for c in clips:
        role='test' if c['role']=='test' else 'tune'
        for r in c['records']:
            out.append(dict(path=r['path'],gt=r['gt'],size=r['size'],group=c['group'],clip=c['clip'],role=role))
    return out,infos,dict(source_selection='previous stratified annotated Freight pilot; reused, not independent',previous=audit)

def metro(z,f):
    infos={x.filename:x for x in z.infolist() if not x.is_dir()}
    candidates=defaultdict(list);errors=Counter();classes=Counter();shapes=Counter()
    for p in sorted(infos):
        if '/Dataset_i/Visible/Obstacle/' not in p or '/label/' not in p or not p.endswith('.json'):continue
        d=re.match(r'(20[0-9]{6})',PurePosixPath(p).stem)
        im=p.replace('/label/','/image/')[:-5]+'.png'
        if not d or im not in infos:errors['invalid_pair']+=1;continue
        candidates[d.group(1)].append((p,im))
    selected=[]
    # Independent of model scores: sample labels by fixed hash within up to
    # eight dates; stratify a fixed per-date subset by positive support.
    for group in sorted(candidates,key=key)[:8]:
        pool=sorted(candidates[group],key=lambda x:key(x[0]))[:24]
        pos=[];neg=[];other=[]
        for p,im in pool:
            try:
                g,n,size,st=parse_metro(z.read(p));classes.update(n);shapes.update(st)
                r=dict(path=im,gt=g,size=size,group=group,clip=group,role='test')
                if (g[:,6]>0).any():pos.append(r)
                elif len(g)==0:neg.append(r)
                else:other.append(r)
            except Exception as e:errors[type(e).__name__]+=1
        chosen=pos[:6]+neg[:6];left=pos[6:]+neg[6:]+other
        chosen+=sorted(left,key=lambda x:key(x['path']))[:max(0,12-len(chosen))]
        selected+=chosen
    return selected,infos,dict(source_selection='fixed annotation-stratified sample, at most eight date groups and twelve images per group',candidate_dates=len(candidates),label_classes=dict(classes),shape_types=dict(shapes),label_errors=dict(errors))

def stability(gt,raw,stats):
    # Label diagnostic only: classify original .25 detections with 1:1
    # matching, ignore ambiguous labels as in the main metric.
    valid=gt[gt[:,6]>0,2:6];ignored=gt[gt[:,6]<=0,2:6]
    p=raw[raw[:,4]>=.25];inds=np.flatnonzero(raw[:,4]>=.25)
    sim=iou(valid,p[:,:4]);ok=sim>=.5;i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    good={int(y) for x,y in zip(i,j) if ok[x,y]}
    out={}
    for v,s in stats.items():
        a=dict(tp_n=0,fp_n=0,tp_matched=0,fp_matched=0,tp_overlap=0.,fp_overlap=0.)
        for k,r in enumerate(p):
            if k not in good and iou(r[:4],valid).max(initial=0)<.5 and iou(r[:4],ignored).max(initial=0)>=.5:continue
            label='tp' if k in good else 'fp';idx=inds[k]
            a[label+'_n']+=1;a[label+'_matched']+=int(s['support'][idx]>0)
            a[label+'_overlap']+=float(s['overlap'][idx])
        out[v]=a
    return out

def coverage(gt,views,w,h):
    valid=gt[gt[:,6]>0,2:6];s=min(SIZE/w,SIZE/h)
    # Common size bin in baseline detector-input pixels. An oracle maximum
    # cardinality match at .01 estimates proposal ceiling, not attainable recall.
    bins=np.digitize(valid[:,3]*s,[32,96])
    out={}
    for name,p in views.items():
        sim=iou(valid,p[:,:4]);ok=sim>=.5
        a,b=linear_sum_assignment(-ok.astype(float)*(1000+sim))
        used={int(i) for i,j in zip(a,b) if ok[i,j]}
        out[name]={f'n_{k}':int(np.sum(bins==k)) for k in range(3)}
        out[name].update({f'matched_{k}':sum(i in used for i in np.flatnonzero(bins==k)) for k in range(3)})
        out[name]['proposals']=len(p)
    return out

def process(file,det,out):
    archive=file['key'];data=[];curves={};meta=[];diag=defaultdict(Counter);errors=[];seconds=defaultdict(float);ceil=defaultdict(Counter)
    f=CachedZip(file['links'].get('content') or file['links']['self'])
    with zipfile.ZipFile(f) as z:
        records,info,audit=(freight if archive=='Freight Rail.zip' else metro)(z,f)
        assert records,('no images selected',archive)
        # Work in small batches to bound decoded image memory; collect only
        # aggregate counts and score-prefix curves, never publish raw boxes.
        for start in range(0,len(records),8):
            batch=[]
            for r in records[start:start+8]:
                try:
                    im=cv2.imdecode(np.frombuffer(z.read(r['path']),np.uint8),cv2.IMREAD_COLOR)
                    assert im is not None and (im.shape[1],im.shape[0])==r['size']
                    batch.append((r,im))
                except Exception as e:errors.append(dict(group=r['group'],error=type(e).__name__+': '+str(e)[:150]))
            if not batch:continue
            calls=[0]
            def timed(images,size):
                t=time.monotonic();p=det(images,size);seconds[VIEWS[calls[0]]]+=time.monotonic()-t;calls[0]+=1;return p
            views=run_views([im for r,im in batch],timed);sets,ss=build_sets(views)
            for k,(r,im) in enumerate(batch):
                i=len(data);row=dict(scene=r['group'],clip=r['clip'],role=r['role'],gt=int((r['gt'][:,6]>0).sum()))
                for m,(pp,qq) in sets.items():
                    b=pack([r['gt']],[pp[k]],[qq[k]],r['group'],r['clip'],r['role']);curves[i,m]=prefix(b,b['score'])
                    if m=='raw':row['base_tp'],row['base_fp']=at(curves[i,m],.25)
                data.append(row)
                for v,a in coverage(r['gt'],{v:p[k] for v,p in views.items()},im.shape[1],im.shape[0]).items():ceil[(r['role'],v)].update(a)
                for v,a in stability(r['gt'],views['raw'][k],{v:vs[k] for v,vs in ss.items()}).items():
                    diag[(r['role'],v)].update(a)
            print('FOVEA_BATCH',archive,len(data),'of',len(records),flush=True)
    audit.update(archive=archive,checksum=file.get('checksum'),selected=len(records),completed=len(data),groups=len({b['scene'] for b in data}),range_bytes=f.received,errors=errors,inference_seconds=dict(seconds),proposal_ceiling=[dict(role=r,view=v,**dict(a)) for (r,v),a in ceil.items()],stability=[dict(role=r,view=v,**dict(a)) for (r,v),a in diag.items()])
    (out/(archive.split('.')[0]+'_audit.json')).write_text(json.dumps(audit,indent=2))
    return data,curves,audit

def evaluate(data,cc,domain,policy=None):
    if policy is None:
        dev=[b for b in data if b['role']=='tune'];assert sum(b['gt'] for b in dev)>0
        bt=sum(b['base_tp'] for b in dev);bf=sum(b['base_fp'] for b in dev);policy={}
        for budget in BUDGETS:
            cap=bf+int(budget*(bt+bf));p={m:pick(aggregate(data,cc,m,'tune'),cap) for m in METHODS}
            selected=max(METHODS,key=lambda m:(p[m][1],-p[m][2],-METHODS.index(m)))
            policy[str(budget)]=dict(method=selected,thresholds={m:p[m][0] for m in METHODS},tune_counts={m:[int(p[m][1]),int(p[m][2])] for m in METHODS})
    test=[b for b in data if b['role']=='test'];assert test
    bt=sum(b['base_tp'] for b in test);bf=sum(b['base_fp'] for b in test);gt=sum(b['gt'] for b in test)
    rows=[];per=[]
    for budget in BUDGETS:
        cap=bf+int(budget*(bt+bf))
        for m in METHODS:
            th=policy[str(budget)]['thresholds'][m];tp=fp=0;groups=defaultdict(Counter)
            for i,b in enumerate(data):
                if b['role']!='test':continue
                t,f=at(cc[i,m],th);tp+=t;fp+=f
                groups[b['scene']].update(dict(tp=t,fp=f,gt=b['gt'],base_tp=b['base_tp'],base_fp=b['base_fp']))
            _,mt,mf=pick(aggregate(data,cc,m,'test'),cap)
            rows.append(dict(method=m,budget=budget,threshold=th,tp=tp,fp=fp,fn=gt-tp,delta_tp=tp-bt,delta_fp=fp-bf,matched_tp=int(mt),matched_fp=int(mf),cap=cap))
            per.extend(dict(group=g,method=m,budget=budget,**dict(a)) for g,a in groups.items())
    return dict(domain=domain,base_tp=bt,base_fp=bf,gt=gt,test_frames=len(test),policy=policy,results=rows,per_group=per)

def main(out,weights):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    r=requests.get(RECORD,timeout=30);r.raise_for_status();rec=r.json();assert rec['metadata']['license']['id']=='cc-by-4.0'
    files={f['key']:f for f in rec['files']};det=Detector(weights)
    d,c,a=process(files['Freight Rail.zip'],det,out);s=evaluate(d,c,'freight')
    sha=hashlib.sha256(Path(weights).read_bytes()).hexdigest();assert sha==SHA
    s.update(audit=a,weights_sha256=sha);(out/'freight.json').write_text(json.dumps(s,indent=2));print('FOVEA_SUMMARY',json.dumps({k:v for k,v in s.items() if k!='per_group'}),flush=True)
    try:
        d,c,a=process(files['Metro.zip'],det,out);e=evaluate(d,c,'metro',s['policy']);e.update(audit=a,weights_sha256=sha);(out/'metro.json').write_text(json.dumps(e,indent=2));print('FOVEA_SUMMARY',json.dumps({k:v for k,v in e.items() if k!='per_group'}),flush=True)
    except Exception as ex:
        msg=dict(status='METRO_UNAVAILABLE',error=type(ex).__name__+': '+str(ex)[:400]);(out/'metro_error.json').write_text(json.dumps(msg,indent=2));print('FOVEA_ERROR',json.dumps(msg),flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,scope='actual annotated MRSI frames; fixed nonuniform sampling, CLAHE and tiling; identical selection to phase experiment; thresholds from Freight; exploratory'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--weights',default='yolov8n.pt');a=p.parse_args();main(a.output,a.weights)
