"""Joint detector and dense-logit correction training and sharded real-image evaluation.
No image, annotation, anchor feature or per-box output leaves the runner.
"""
import argparse,json,os,time,zipfile,hashlib,copy
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_architecture_screen import acquire_fit,source,fetch_batch
from run_remaining_groups import inventory,select_windows,LARGE_SHA
from run_cross_support import ir_inventory
from run_motion import SHA
from run_support_shard import sha
from architecture_aggregate import counts,sum_counters
from architecture_screen import make_model
from dual_infer import Detector,prepare
from support_shards import atomic,digest
from joint_rank import *

def old_state(args):
    a=json.loads((args.reference/'fit_state.json').read_text())
    assert a['status']=='COMPLETE' and digest(a)==SOURCE_TRAINING_SHA and a['manifest']['base_sha']==SHA
    return a
def base_model(weights):
    assert sha(weights)==SHA
    m=YOLO(str(weights)).model.float().eval()
    for p in m.parameters():p.requires_grad_(False)
    return m
def prior_state(args,ref):
    s=json.loads((args.prior/'fit_state.json').read_text())
    assert s['status']=='COMPLETE' and s['commit']==DENSE_COMMIT and s['source_training_sha']==SOURCE_TRAINING_SHA
    assert s['base_sha']==SHA and s['manifest']['groups_data']==ref['manifest']['groups_data']
    return s
def native_model(base,ref,path,kind):
    model,_=make_model(base,kind);w=path/'weights'/(kind+'.pt')
    assert sha(w)==ref['models'][kind]['sha256']
    model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True)
    return model.eval()
def train(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True);(out/'weights').mkdir(exist_ok=True)
    ref=old_state(args);base=base_model(args.weights);adapted=native_model(base,ref,args.reference,'neck_head')
    fit,manifest=acquire_fit(out,args.seconds)
    assert manifest['groups_data']==ref['manifest']['groups_data']
    teacher=teacher_rows(adapted,fit,TRAIN_SIZE,BATCH)
    state=dict(status='INCOMPLETE',source_training_sha=SOURCE_TRAINING_SHA,manifest=manifest,base_sha=SHA,models={},frames=len(fit),gt=sum(len(r['gt']) for r in fit),commit=os.environ.get('GITHUB_SHA','local'))
    atomic(out/'fit_state.json',state)
    X,_=prepare([fit[0]['im']],128)
    before={k:v.detach().clone() for k,v in adapted.state_dict().items()}
    for kind in TRAINED:
        model,corr,meta=train_joint(adapted,kind,fit,teacher)
        w=out/'weights'/(kind+'.pt')
        # A frozen detector need not be duplicated in the correction artifact.
        payload=dict(model=model.state_dict() if kind in JOINT else None,correction=corr.state_dict() if corr is not None else None)
        torch.save(payload,w)
        reopened,c=make_joint(adapted,kind)
        data=torch.load(w,map_location='cpu',weights_only=True)
        if data['model'] is not None:reopened.load_state_dict(data['model'],strict=True)
        if c is not None:c.load_state_dict(data['correction'],strict=True)
        with torch.no_grad():
            p,r,*_=forward_raw(model,X,corr);q,s,*_=forward_raw(reopened,X,c)
            torch.testing.assert_close(p,q,rtol=0,atol=0)
            for a,b in zip(r,s):torch.testing.assert_close(a,b,rtol=0,atol=0)
            torch.testing.assert_close(p,model.model[-1]._inference(r),rtol=1e-6,atol=1e-7)
        state['models'][kind]=dict(meta,sha256=sha(w),reopen_verified=True)
        atomic(out/'fit_state.json',state);print('JOINT_MODEL',json.dumps(state['models'][kind]),flush=True)
        del model,corr,reopened,c,payload,data
    assert len({v['steps'] for v in state['models'].values()})==1
    assert all(torch.equal(v,before[k]) for k,v in adapted.state_dict().items())
    state['status']='COMPLETE';atomic(out/'fit_state.json',state)
    print('JOINT_FIT',json.dumps({k:v for k,v in state.items() if k!='manifest'}),flush=True)

def load_models(args):
    ref=old_state(args);prior=prior_state(args,ref);state=json.loads((args.models/'fit_state.json').read_text())
    assert state['status']=='COMPLETE' and state['source_training_sha']==SOURCE_TRAINING_SHA
    assert state['commit']==os.environ.get('GITHUB_SHA','local') and state['manifest']['groups_data']==ref['manifest']['groups_data']
    assert set(state['models'])==set(TRAINED)
    base=base_model(args.weights);m={'raw':base,'larger':YOLO('yolov8s.pt').model.float().eval()}
    assert sha('yolov8s.pt')==LARGE_SHA
    for k,v in [('native_head','head'),('native_neck','neck_head')]:
        m[k]=native_model(base,ref,args.reference,v)
    for k,v in [('M3','visual_rank'),('M3score','score_rank')]:
        c=Correction(v);w=args.prior/'weights'/(v+'.pt')
        assert sha(w)==prior['models'][v]['sha256'];c.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True);m[k]=c.eval()
    for kind in TRAINED:
        model,corr=make_joint(m['native_neck'],kind);w=args.models/'weights'/(kind+'.pt')
        assert sha(w)==state['models'][kind]['sha256'];data=torch.load(w,map_location='cpu',weights_only=True)
        if kind in JOINT:model.load_state_dict(data['model'],strict=True)
        else:assert data['model'] is None
        if corr is not None:corr.load_state_dict(data['correction'],strict=True)
        m[kind]=(model.eval(),corr)
    old=Detector(args.weights,args.old/'specialist_head.pt',args.old/'policy.json')
    assert old.size==EVAL_SIZE and old.spec['policy']['0.01']['thresholds']['shared_head']==[.25,.8]
    return m,state,old

def infer(m,old,rows,timing,verify):
    ims=[r['im'] for r in rows]
    def timed(name,call):
        t=time.monotonic();v=call();timing[name]=timing.get(name,0.)+time.monotonic()-t;return v
    X,meta=timed('preprocessing',lambda:prepare(ims,EVAL_SIZE))
    with torch.no_grad():
        p,f,z,_=timed('raw_capture',lambda:capture(m['raw'],X))
        pred={'raw':p};boxes={'raw':timed('raw_nms',lambda:unpack(p,meta,EVAL_SIZE))}
        for name in ('M3','M3score'):
            q,bb=timed(name,lambda name=name:(lambda q:(q,unpack(q,meta,EVAL_SIZE)))(m[name].correct(p,f,z)))
            pred[name]=q;boxes[name]=bb
        for name in ('larger','native_head','native_neck'):
            q,bb=timed(name,lambda name=name:(lambda q:(q,unpack(q,meta,EVAL_SIZE)))(single_forward(m[name],X)))
            pred[name]=q;boxes[name]=bb
        for name in TRAINED:
            net,c=m[name]
            def one():
                q,r,*_=forward_raw(net,X,c)
                return q,r,unpack(q,meta,EVAL_SIZE)
            q,r,bb=timed(name,one)
            if verify:
                torch.testing.assert_close(q,net.model[-1]._inference(r),rtol=1e-6,atol=1e-7)
                if name in ('M4','M5'):
                    assert torch.equal(q[:,:4],pred['native_neck'][:,:4]) and torch.equal(q[:,5:],pred['native_neck'][:,5:])
            pred[name]=q;boxes[name]=bb
        a,b=timed('old_shared_forward',lambda:shared_forward(old.base,old.adapted,X))
        boxes['old_shared']=timed('old_shared_nms_gate',lambda:[accept(v,w,.25,.8) for v,w in zip(unpack(a,meta,EVAL_SIZE),unpack(b,meta,EVAL_SIZE))])
    return pred,boxes,meta

def fresh(ident,ids,cohort):
    return dict(identity=ident,ids=ids,cohort=cohort,done={},status='INCOMPLETE',frames=0,gt=0,raw25=dict(tp=0,fp=0,fn=0,gt=0,frames=0),
      grid={m:np.zeros((len(GRID),2),int).tolist() for m in METHODS},counts={},diagnostics={},errors=[],timing={})
def merge(table,key,x):table[key]=sum_counters((table.get(key,{}),x))

def group(args):
    g=args.group;role='tune' if g in TUNE else 'test' if g in TEST else 'stress'
    cal=json.loads(args.calibration.read_text()) if args.calibration else None
    assert (role=='tune')==(cal is None)
    m,state,old=load_models(args);training_sha=digest(state)
    if cal:assert cal['training_sha']==training_sha
    d,name,file,f=source(g,args.seconds);out=args.output;out.mkdir(parents=True,exist_ok=True)
    ident=dict(group=g,role=role,training_sha=training_sha,source_training_sha=SOURCE_TRAINING_SHA,archive=file['checksum'],calibration_sha=digest(cal) if cal else None,commit=os.environ.get('GITHUB_SHA','local'),prior_state_sha=digest(json.loads((args.prior/'fit_state.json').read_text())),old_head_sha=sha(args.old/'specialist_head.pt'),old_policy_sha=sha(args.old/'policy.json'))
    with zipfile.ZipFile(f) as z:
        if d=='IR':gg,info=ir_inventory(z)
        else:gg,info,_=inventory(z,d)
        ordered=select_windows(gg[name],72)
        batches={'tune':ordered[:18]} if role=='tune' else {'replay':ordered[:18],'tail':ordered[54:72]}
        for cohort,chosen in batches.items():
            items=[(digest([p,i]),(p,i)) for p,i in chosen];ids=[v[0] for v in items];assert len(ids)==len(set(ids))
            path=out/cohort/'checkpoint.json';candidates=[fresh(ident,ids,cohort)]
            paths=list(args.resume.glob('**/checkpoint.json')) if args.resume and args.resume.exists() else []
            if path.exists():paths.append(path)
            for p in paths:
                x=json.loads(p.read_text())
                if x['identity']==ident and x['ids']==ids and x['cohort']==cohort:
                    assert set(x['done'])<=set(ids) and x['frames']==sum(v=='scored' for v in x['done'].values())
                    candidates.append(x)
            s=max(candidates,key=lambda x:(len(x['done']),x['status']=='COMPLETE'));atomic(path,s)
            if s['status']=='COMPLETE':continue
            if not ids:assert cohort=='tail';s['status']='COMPLETE';atomic(path,s);continue
            try:
                todo=[v for v in items if v[0] not in s['done']]
                for k in range(0,len(todo),BATCH):
                    rows,bad=fetch_batch(z,f,info,todo[k:k+BATCH],d);s['done'].update(bad)
                    if rows:
                        pred,boxes,meta=infer(m,old,rows,s['timing'],s['frames']==0)
                        for j,r in enumerate(rows):
                            gt=r['gt'];n=len(gt);p={k:v[j] for k,v in boxes.items()};raw=p['raw'][p['raw'][:,4]>=.25]
                            tp,fp=direct_counts(gt,raw);s['raw25']=sum_counters((s['raw25'],counts(tp,fp,n,1)))
                            for method in METHODS:
                                q=p[method]
                                curve=np.asarray([direct_counts(gt,q[q[:,4]>=t]) for t in GRID],int)
                                s['grid'][method]=(np.asarray(s['grid'][method])+curve).tolist()
                                merge(s['diagnostics'],method,dense_diagnostic(pred[method][j],gt,q,meta[j],EVAL_SIZE))
                            if cal:
                                fixed={'raw25':raw,'larger25':p['larger'][p['larger'][:,4]>=.25],
                                       'neck30':p['native_neck'][p['native_neck'][:,4]>=.3],'old_shared':p['old_shared']}
                                fixed['new_shared_head']=accept(p['raw'],p['native_head'],.25,.65)
                                for method,v in cal['methods'].items():
                                    q=p[method];fixed[method]=q[q[:,4]>=v['threshold']]
                                    fixed[method+'_pooled']=q[q[:,4]>=v['pooled_threshold']]
                                fixed['selected']=fixed[cal['selected']]
                                for method,v in fixed.items():merge(s['counts'],method,dict(fp_types(gt,v),gt=n,frames=1))
                            s['done'][r['id']]='scored';s['frames']+=1;s['gt']+=n
                    atomic(path,s);print('JOINT_PROGRESS',g,cohort,len(s['done']),len(ids),s['frames'],flush=True)
                assert len(s['done'])==len(ids)
                if cohort!='tail':assert s['frames']>0
                s['status']='COMPLETE';atomic(path,s);print('JOINT_COMPLETE',g,cohort,s['frames'],s['gt'],flush=True)
            except Exception as e:
                s['errors'].append(type(e).__name__+': '+str(e)[:300]);atomic(path,s);raise
    f.session.close()
def read_shards(path,groups,cohort):
    found={}
    for p in path.glob('**/checkpoint.json'):
        s=json.loads(p.read_text());g=s['identity']['group']
        if g not in groups or s['cohort']!=cohort or s['status']!='COMPLETE':continue
        assert set(s['done'])==set(s['ids']) and s['frames']==sum(v=='scored' for v in s['done'].values())
        if g in found:assert all(s[k]==found[g][k] for k in ('identity','ids','done','raw25','grid','counts','diagnostics'))
        else:found[g]=s
    assert set(found)==set(groups),('missing complete group',set(groups)-set(found))
    a=[found[g] for g in groups]
    for k in ('role','training_sha','source_training_sha','calibration_sha','commit','prior_state_sha','old_head_sha','old_policy_sha'):
        assert len({s['identity'][k] for s in a})==1
    return a
def summarize(shards,cal,groups):
    assert tuple(s['identity']['group'] for s in shards)==groups
    assert all(s['identity']['calibration_sha']==digest(cal) and s['identity']['training_sha']==cal['training_sha'] for s in shards)
    total={};diag={};per=[];audit=[];matched=[]
    for s in shards:
        g=s['identity']['group']
        audit.append(dict(group=g,selected=len(s['ids']),scored=s['frames'],gt=s['gt'],exclusions={id:v for id,v in s['done'].items() if v!='scored'}))
        for m,v in s['counts'].items():merge(total,m,v);per.append(dict(group=g,method=m,**v))
        for m,v in s['diagnostics'].items():merge(diag,m,v)
    if total:
        cap=total['raw25']['fp'];gt=total['raw25']['gt'];frames=total['raw25']['frames']
        for m in METHODS:
            a=sum((np.asarray(s['grid'][m],int) for s in shards),np.zeros((len(GRID),2),int))
            idx=np.flatnonzero(a[:,1]<=cap);j=max(idx,key=lambda k:(a[k,0],-a[k,1],GRID[k]))
            matched.append(dict(method=m,threshold=GRID[j],cap=cap,**counts(a[j,0],a[j,1],gt,frames)))
    return dict(totals=total,per_group=per,diagnostics=diag,audit=audit,timing=sum_counters(s['timing'] for s in shards),retrospective=matched,
        scope='Previously inspected groups; tail excludes first 54 in this order, possible overlap with other historical samples. Not independent external RGB confirmation.')
def main():
    torch.set_num_threads(2);cv2.setNumThreads(2)
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('train');a.add_argument('--weights',type=Path,required=True);a.add_argument('--reference',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--seconds',type=int,default=2000)
    a=sub.add_parser('group');a.add_argument('--group',choices=TUNE+TEST+STRESS,required=True);a.add_argument('--weights',type=Path,required=True);a.add_argument('--reference',type=Path,required=True);a.add_argument('--models',type=Path,required=True);a.add_argument('--prior',type=Path,required=True);a.add_argument('--old',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--resume',type=Path);a.add_argument('--calibration',type=Path);a.add_argument('--seconds',type=int,default=2000)
    a=sub.add_parser('calibrate');a.add_argument('--shards',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('summarize');a.add_argument('--shards',type=Path,required=True);a.add_argument('--calibration',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--stress',action='store_true')
    a=p.parse_args()
    if a.command=='train':train(a)
    elif a.command=='group':group(a)
    elif a.command=='calibrate':
        ss=read_shards(a.shards,TUNE,'tune');c=calibration(ss,ss[0]['identity']['training_sha']);atomic(a.output,c);print('JOINT_CALIBRATION',json.dumps(c),flush=True)
    else:
        c=json.loads(a.calibration.read_text());g=STRESS if a.stress else TEST
        r=read_shards(a.shards,g,'replay');t=read_shards(a.shards,g,'tail')
        assert all(not(set(x['ids'])&set(y['ids'])) for x,y in zip(r,t))
        v=dict(policy=c,replay=summarize(r,c,g),tail=summarize(t,c,g))
        atomic(a.output,v);print('JOINT_SUMMARY',json.dumps(v),flush=True)
if __name__=='__main__':main()
