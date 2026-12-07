"""Use the real visual pipeline on user-provided, independently grouped annotated clips.
Manifest is local JSON; images and annotations never enter the exported model or metrics.
"""
import argparse,json,hashlib,time
from collections import defaultdict
from pathlib import Path
import cv2,numpy as np,joblib
from run_visual import Detector,prepare,fit_models,scores,prefix,curve,pick,METHODS,BUDGETS

def load_manifest(path):
    path=Path(path).resolve();spec=json.loads(path.read_text())
    assert spec['schema']=='real-video-1' and isinstance(spec['clips'],list)
    groups=defaultdict(set);names=set();clips=[]
    for c in spec['clips']:
        name=str(c['clip']);group=str(c['group']);role=c['role']
        assert name and group and name not in names and role in ('fit','tune','test')
        names.add(name);groups[group].add(role)
        fd=(path.parent/c['frames_dir']).resolve();lp=(path.parent/c['labels']).resolve()
        labels=json.loads(lp.read_text());assert isinstance(labels,dict) and labels
        # The manifest declares exact order, including annotated negatives.
        files=c['frames'];assert len(files)>=2 and len(files)==len(set(files))
        assert set(files)==set(labels),'every selected frame must have explicit labels, including empty lists'
        assert all(Path(f).name==f and (fd/f).is_file() for f in files)
        gt=[]
        for f in files:
            a=np.asarray(labels[f],dtype=float).reshape(-1,4)
            assert np.isfinite(a).all() and (a[:,2:]>0).all() and (a[:,:2]>=0).all()
            gt.append(a)
        clips.append(dict(clip=name,group=group,role=role,frames=[fd/f for f in files],gt=gt))
    assert all(len(r)==1 for r in groups.values()),'leakage: same group in different splits'
    # Two independent groups for each role; not a statistical guarantee.
    assert all(sum(r=={role} for r in groups.values())>=2 for role in ['fit','tune','test'])
    return clips

def score_curves(data,models):
    return {(i,m):prefix(b,scores(b['X'],models,m)) for i,b in enumerate(data) for m in METHODS}

def conservative_threshold(data,cc,m,budget):
    # The same threshold must meet the observed FP cap in every tune group.
    gg=sorted({b['group'] for b in data if b['role']=='tune'})
    c=[]
    for g in gg:
        subset=[dict(b,role='group' if b['role']=='tune' and b['group']==g else 'other') for b in data]
        n=sum(b['base'] for b in subset if b['role']=='group')
        c.append(pick(curve(subset,cc,m,'group'),int(budget*n))[0])
    return max(c)

def at_threshold(data,cc,m,role,th):
    out=[]
    for i,b in enumerate(data):
        if b['role']!=role:continue
        s,v=cc[i,m];k=int(np.sum(s>=th));tp,fp=map(int,v[k])
        out.append(dict(clip=b['scene'],group=b['group'],role=role,base=b['base'],base_tp=b['base_tp'],gt=b['gt'],added_tp=tp,added_fp=fp))
    return out

def evaluate_groups(data,models):
    cc=score_curves(data,models);rows=[];per=[];policy={}
    for budget in BUDGETS:
        all_th={m:conservative_threshold(data,cc,m,budget) for m in METHODS}
        dev={m:at_threshold(data,cc,m,'tune',all_th[m]) for m in METHODS}
        selected=max(METHODS,key=lambda m:(sum(r['added_tp'] for r in dev[m]),-sum(r['added_fp'] for r in dev[m]),-METHODS.index(m)))
        policy[str(budget)]=dict(method=selected,threshold=all_th[selected],all_thresholds=all_th)
        for m in METHODS:
            th=all_th[m];r=at_threshold(data,cc,m,'test',th)
            # All actual test groups reported, with no tuning on their data.
            for x in dev[m]+r:per.append(dict(method=m,budget=budget,threshold=th,**x))
            n=sum(x['base'] for x in r);cap=int(budget*n);_,tp,fp=pick(curve(data,cc,m,'test'),cap)
            grouped={}
            for g in sorted({x['group'] for x in r}):
                rr=[x for x in r if x['group']==g];ng=sum(x['base'] for x in rr);fg=sum(x['added_fp'] for x in rr)
                grouped[g]=dict(base=ng,fp=fg,cap=int(budget*ng),pass_cap=fg<=int(budget*ng))
            rows.append(dict(method=m,budget=budget,threshold=th,fixed_tp=sum(x['added_tp'] for x in r),fixed_fp=sum(x['added_fp'] for x in r),fp_cap=cap,matched_tp=int(tp),matched_fp=int(fp),group_budget=grouped))
    return dict(results=rows,per_clip=per,policy=policy)

def main(path,weights,out):
    start=time.monotonic();clips=load_manifest(path);out.mkdir(parents=True,exist_ok=True)
    # First produce fit/tune predictions. No test annotation is used for model selection.
    det=Detector(weights);data=[]
    for c in sorted(clips,key=lambda x:({'fit':0,'tune':1,'test':2}[x['role']],x['clip'])):
        ims=[cv2.imread(str(p)) for p in c['frames']];assert all(x is not None for x in ims)
        for im,g in zip(ims,c['gt']):
            h,w=im.shape[:2];assert np.all(g[:,0]+g[:,2]<=w+1) and np.all(g[:,1]+g[:,3]<=h+1)
        b=prepare(ims,c['gt'],det,c['clip'],c['role']);b['group']=c['group'];data.append(b);print('CLIP',c['clip'],json.dumps(b['diag']),flush=True)
    models,meta=fit_models(data);s=evaluate_groups(data,models);w=Path(weights);assert w.is_file()
    sha=hashlib.sha256(w.read_bytes()).hexdigest();s.update(training=meta,weights_sha256=sha,seconds=round(time.monotonic()-start,2),inference_seconds=det.seconds,scope='user-supplied annotated real-image clips; group-disjoint roles; conservative tune-group threshold, no test budget guarantee')
    (out/'summary.json').write_text(json.dumps(s,indent=2));joblib.dump(dict(models=models,policy=s['policy'],weights_sha256=sha),out/'verifier.joblib');print('RESULT',out/'summary.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--weights',default='yolov8n.pt');p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.manifest,a.weights,a.output)
