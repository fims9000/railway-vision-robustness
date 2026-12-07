"""Bounded residual temporal rescoring and multiscale visual confirmation.
Actual railway images only; fixed scoring functions, no fitted classifier.
"""
import argparse,json,hashlib,time,re,zipfile
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import requests,cv2,numpy as np
from scipy.special import expit,logit
from audit_mrsi import RECORD
from run_mrsi import CachedZip,read_label
from run_visual import Detector
from run_motion import prefix,at,aggregate,pick,SHA
from motion import features
from visual import iou,clip_boxes
BUDGETS=(0.,.01,.02)
METHODS=['raw896','raw1280','static_residual','flow_residual','union_conf','union_residual']
CLIP=10
MIN_CLIP=5
OLD_TEST={'8.6','7.11'}
LIMIT_FREIGHT=24
LIMIT_METRO=24
PERSON={'person','pedestrian','human'}
IGNORED={'people','crowd','person_group','group_of_people'}

def stable(x):return hashlib.sha256(('mrsi-bounded-v1:'+str(x)).encode()).hexdigest()

def bounded(p,e,strength=1.):
    return expit(logit(np.clip(p,1e-6,1-1e-6))+strength*(2*np.clip(e,0,1)-1))

def temporal_scores(frames,raw,mode):
    X,idx=features(frames,raw)
    out=[p[:,4].copy() for p in raw]
    start=8 if mode=='static' else 16
    for j,(t,k) in enumerate(idx):
        v=X[j,start:start+4];l=max(v[:2]);r=max(v[2:])
        # Missing side at clip boundary is not treated as negative evidence.
        e=(l+r)/2 if 0<t<len(raw)-1 else l if t>0 else r if t<len(raw)-1 else .5
        out[t][k]=bounded(raw[t][k,4],e)
    return out

def merge(hi,lo):
    sim=iou(hi[:,:4],lo[:,:4])
    # Keep strong-resolution geometry intact. Only genuinely nonoverlapping
    # low-resolution detections enter the union candidate set.
    h=np.max(sim*lo[:,4][None,:],axis=1,initial=0)
    add=lo[np.max(sim,axis=0,initial=0)<.5]
    p=np.vstack([hi,add])
    return p,np.r_[h,np.zeros(len(add))]

def score_sets(frames,lo,hi):
    st=temporal_scores(frames,hi,'static')
    fl=temporal_scores(frames,hi,'flow')
    both=[];cross=[]
    for a,b in zip(hi,lo):
        p,c=merge(a,b);both.append(p);cross.append(c)
    tt=temporal_scores(frames,both,'flow')
    # Cross-scale consensus only adds a bounded confirmation bonus.
    # No independently inferred missing box is emitted.
    union=[np.maximum(p[:,4],q) for p,q in zip(both,cross)]
    residual=[expit(logit(np.clip(t,1e-6,1-1e-6))+.5*c) for t,c in zip(tt,cross)]
    return dict(raw896=(lo,[p[:,4] for p in lo]),raw1280=(hi,[p[:,4] for p in hi]),static_residual=(hi,st),flow_residual=(hi,fl),union_conf=(both,union),union_residual=(both,residual))

def parse_metro(raw):
    obj=json.loads(raw);w=int(obj['imageWidth']);h=int(obj['imageHeight'])
    rows=[];names=Counter();shape_types=Counter()
    for s in obj['shapes']:
        name=str(s['label']).strip().lower();names[name]+=1;shape_types[str(s.get('shape_type','polygon'))]+=1
        if name not in PERSON|IGNORED:continue
        p=np.asarray(s['points'],float)
        assert p.ndim==2 and p.shape[1]==2 and len(p)>=2 and np.isfinite(p).all()
        a=np.clip(p.min(0),0,[w,h]);b=np.clip(p.max(0),0,[w,h]);sz=b-a
        assert np.all(sz>0)
        good=name in PERSON
        rows.append([0,0,*a,*sz,int(good),1 if good else 2,1.])
    return np.asarray(rows,float).reshape(-1,9),names,(w,h),shape_types

def records(z,archive):
    info={x.filename:x for x in z.infolist() if not x.is_dir()}
    pat='/Dataset_1/Obstacle/' if archive=='Freight Rail.zip' else '/Dataset_i/Visible/Obstacle/'
    suffix='.xml' if archive=='Freight Rail.zip' else '.json'
    group=defaultdict(list);errors=Counter()
    for p in sorted(info):
        if pat not in p or '/label/' not in p or not p.endswith(suffix):continue
        stem=PurePosixPath(p).stem;m=re.fullmatch(r'(.+)_([0-9]+)',stem)
        if not m:errors['invalid_name']+=1;continue
        im=p.replace('/label/','/image/')[:-len(suffix)]+'.png'
        if im not in info:errors['no_image']+=1;continue
        pref=m.group(1)
        if archive=='Freight Rail.zip':key='.'.join(pref.split('_')[0].split('.')[:2])
        else:
            # Date prefix prevents different clips from one date entering different roles.
            d=re.match(r'(20[0-9]{6})',pref)
            if not d:errors['no_date']+=1;continue
            key=d.group(1)
        source=str(PurePosixPath(im).parent)+'/'+pref
        group[source].append(dict(image=im,label=p,group=key,index=int(m.group(2)),source=source))
    windows=defaultdict(list)
    for source,rr in group.items():
        rr.sort(key=lambda r:r['index']);runs=[];cur=[]
        for r in rr:
            if cur and r['index']!=cur[-1]['index']+1:runs.append(cur);cur=[]
            cur.append(r)
        if cur:runs.append(cur)
        for run in runs:
            if len(run)<MIN_CLIP:continue
            # One centered consecutive clip per run; selection uses filenames only.
            n=min(CLIP,len(run));i=(len(run)-n)//2;v=run[i:i+n];windows[v[0]['group']].append(v)
    # Round-robin across filename/date groups, not across detector outcomes.
    groups=sorted(windows,key=stable);selected=[];limit=LIMIT_FREIGHT if archive=='Freight Rail.zip' else LIMIT_METRO
    queues={g:sorted(windows[g],key=lambda v:stable(v[0]['source']+':'+str(v[0]['index']))) for g in groups}
    while len(selected)<limit and any(queues.values()):
        for g in groups:
            if queues[g] and len(selected)<limit:selected.append(queues[g].pop(0))
    return selected,info,dict(groups=len(groups),candidate_windows=sum(map(len,windows.values())),name_errors=dict(errors))

def pack(gts,raw,scores,scene,clip,role):
    matches=[];keep=[];ss=[];gt=0
    for t,(g,p,q) in enumerate(zip(gts,raw,scores)):
        yes=(g[:,6]>0)&(g[:,7]==1);valid=g[yes,2:6];ignored=g[~yes,2:6];gt+=len(valid)
        for b,s in zip(p,q):
            hits=np.flatnonzero(iou(b[:4],valid)[0]>=.5).tolist()
            skip=not hits and iou(b[:4],ignored).max(initial=0)>=.5
            matches.append((t,hits));keep.append(not skip);ss.append(s)
    return dict(scene=scene,clip=clip,role=role,gt=gt,matches=matches,keep=np.asarray(keep,bool),score=np.asarray(ss,float))

def evaluate(data,curves,domain,policy=None):
    if policy is None:
        tune=[b for b in data if b['role']=='tune'];assert tune and sum(b['gt'] for b in tune)>0
        base_t=sum(b['base_tp'] for b in tune);base_f=sum(b['base_fp'] for b in tune);n=base_t+base_f
        policy={}
        for budget in BUDGETS:
            cap=base_f+int(budget*n)
            # Pooled threshold chosen only on Freight development groups.
            cand={m:pick(aggregate(data,curves,m,'tune'),cap) for m in METHODS}
            selected=max(METHODS,key=lambda m:(cand[m][1],-cand[m][2],-METHODS.index(m)))
            policy[str(budget)]=dict(method=selected,thresholds={m:cand[m][0] for m in METHODS},tune_tp={m:int(cand[m][1]) for m in METHODS},tune_fp={m:int(cand[m][2]) for m in METHODS})
    rr=[];per=[];test=[b for b in data if b['role']=='test'];assert test
    bt=sum(b['base_tp'] for b in test);bf=sum(b['base_fp'] for b in test);gt=sum(b['gt'] for b in test);assert gt>0,('no scored persons',domain)
    for budget in BUDGETS:
        cap=bf+int(budget*(bt+bf));p=policy[str(budget)]
        for m in METHODS:
            th=p['thresholds'][m];tp=fp=0
            for i,b in enumerate(data):
                if b['role']!='test':continue
                t,f=at(curves[i,m],th);tp+=t;fp+=f;per.append(dict(scene=b['scene'],clip=b['clip'],method=m,budget=budget,threshold=th,gt=b['gt'],base_tp=b['base_tp'],base_fp=b['base_fp'],tp=t,fp=f))
            _,mt,mf=pick(aggregate(data,curves,m,'test'),cap)
            rr.append(dict(method=m,budget=budget,selected=p['method'],threshold=th,tp=tp,fp=fp,fn=gt-tp,delta_tp=tp-bt,delta_fp=fp-bf,matched_tp=int(mt),matched_fp=int(mf),cap=cap))
    return dict(domain=domain,base_tp=bt,base_fp=bf,gt=gt,policy=policy,results=rr,per_clip=per)

def process(file,det,out):
    archive=file['key'];data=[];curves={};meta=[];classes=Counter();shapes=Counter();errors=[];t896=t1280=tpost=0.
    f=CachedZip(file['links'].get('content') or file['links']['self'])
    with zipfile.ZipFile(f) as z:
        selected,info,audit=records(z,archive)
        assert len(selected)>=6,('too few source windows',archive,len(selected))
        for seq in selected:
            clip=seq[0]['source']+':'+str(seq[0]['index']);scene=seq[0]['group']
            role='test' if archive=='Metro.zip' or scene in OLD_TEST else 'tune'
            try:
                f.prefetch(z,[info[r['label']] for r in seq])
                gg=[];sizes=[]
                for r in seq:
                    if archive=='Freight Rail.zip':
                        g,n,size=read_label(z.read(r['label']));st={}
                    else:g,n,size,st=parse_metro(z.read(r['label']))
                    classes.update(n);shapes.update(st);gg.append(g);sizes.append(size)
                f.prefetch(z,[info[r['image']] for r in seq])
                ims=[cv2.imdecode(np.frombuffer(z.read(r['image']),np.uint8),cv2.IMREAD_COLOR) for r in seq]
                assert all(im is not None and (im.shape[1],im.shape[0])==sz for im,sz in zip(ims,sizes))
                assert len(set(sizes))==1
            except Exception as e:
                errors.append(dict(clip=clip,error=type(e).__name__+': '+str(e)[:300]));continue
            a=det.seconds;lo=det(ims,896);t896+=det.seconds-a
            a=det.seconds;hi=det(ims,1280);t1280+=det.seconds-a
            lo=[clip_boxes(p,im.shape[1],im.shape[0]) for p,im in zip(lo,ims)];hi=[clip_boxes(p,im.shape[1],im.shape[0]) for p,im in zip(hi,ims)]
            a=time.monotonic();sets=score_sets(ims,lo,hi);tpost+=time.monotonic()-a
            i=len(data);row=None
            for m,(p,q) in sets.items():
                b=pack(gg,p,q,scene,clip,role);curves[i,m]=prefix(b,b['score'])
                if m=='raw1280':row=dict(scene=scene,clip=clip,role=role,gt=b['gt'],frames=len(ims));row['base_tp'],row['base_fp']=at(curves[i,m],.25)
            assert row is not None;data.append(row);meta.append(row)
            print('CLIP',archive,json.dumps(row),flush=True)
        audit.update(archive=archive,checksum=file.get('checksum'),selected_windows=len(selected),completed_windows=len(data),groups_completed=len({b['scene'] for b in data}),frames=sum(b['frames'] for b in data),class_counts=dict(classes),shape_types=dict(shapes),errors=errors,range_bytes=f.received,inference896=t896,inference1280=t1280,postprocessing_all_variants=tpost,clips=meta)
        (out/(archive.split('.')[0]+'_audit.json')).write_text(json.dumps(audit,indent=2));print('BOUNDED_AUDIT',json.dumps(audit),flush=True)
    return data,curves,audit

def main(out,weights):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);r=requests.get(RECORD,timeout=30);r.raise_for_status();rec=r.json();assert rec['metadata']['license']['id']=='cc-by-4.0'
    files={f['key']:f for f in rec['files']};det=Detector(weights)
    d,c,a=process(files['Freight Rail.zip'],det,out);s=evaluate(d,c,'freight')
    sha=hashlib.sha256(Path(weights).read_bytes()).hexdigest();assert sha==SHA
    s.update(audit=a,weights_sha256=sha);(out/'freight.json').write_text(json.dumps(s,indent=2));print('BOUNDED_SUMMARY',json.dumps({k:v for k,v in s.items() if k not in ('per_clip','audit')}),flush=True)
    try:
        d,c,a=process(files['Metro.zip'],det,out);e=evaluate(d,c,'metro',s['policy']);e.update(audit=a,weights_sha256=sha);(out/'metro.json').write_text(json.dumps(e,indent=2));print('BOUNDED_SUMMARY',json.dumps({k:v for k,v in e.items() if k not in ('per_clip','audit')}),flush=True)
    except Exception as ex:
        msg=dict(status='METRO_UNAVAILABLE',error=type(ex).__name__+': '+str(ex)[:500]);(out/'metro_error.json').write_text(json.dumps(msg,indent=2));print('BOUNDED_ERROR',json.dumps(msg),flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,scope='actual MRSI images, filename-only stratified source selection, previously inspected Freight groups and new Metro archive; physical frame continuity and annotation completeness unverified; no railway safety claim'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--weights',default='yolov8n.pt');a=p.parse_args();main(a.output,a.weights)
