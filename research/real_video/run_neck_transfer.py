"""New transfer screen using exact architecture weights. Existing RGB groups
remain exploratory. Replay first 18; extra tail ranks 36:54 avoid the prior
36-frame sample under this selection, not every historical experiment.
"""
import argparse,json,os,time,zipfile
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_architecture_screen import source,inventory_for,fetch_batch
from run_remaining_groups import LARGE_SHA,inventory,select_windows
from run_cross_support import ir_inventory
from run_motion import SHA
from architecture_screen import make_model,EVAL_SIZE,BATCH
from architecture_aggregate import counts,sum_counters
from dual_head import unpack,single_forward,shared_forward,accept,verify_backbone
from dual_infer import Detector,prepare
from run_support_shard import sha
from support_shards import atomic,digest
from neck_transfer import *

def models(args):
    state=json.loads((args.models/'fit_state.json').read_text())
    assert state['status']=='COMPLETE' and digest(state)==TRAINING_SHA
    assert sha(args.weights)==SHA
    base=YOLO(str(args.weights)).model.float().eval()
    result={'raw':base}
    for kind in ('neck_head','head'):
        m,_=make_model(base,kind);w=args.models/'weights'/(kind+'.pt')
        assert sha(w)==state['models'][kind]['sha256']
        m.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True)
        result[kind]=m.eval()
    verify_prefix(base,result['neck_head']);verify_backbone(base,result['head'])
    old=Detector(args.weights,args.old/'specialist_head.pt',args.old/'policy.json')
    assert old.size==EVAL_SIZE and old.spec['policy']['0.01']['thresholds']['shared_head']==[.25,.8]
    verify_backbone(base,old.adapted)
    result['old']=old.adapted
    result['larger']=YOLO('yolov8s.pt').model.float().eval()
    assert sha('yolov8s.pt')==LARGE_SHA
    return result,dict(old_head_sha=sha(args.old/'specialist_head.pt'),old_policy_sha=sha(args.old/'policy.json'))

def predict(m,ims,timing,verify,controls):
    t=time.monotonic();X,meta=prepare(ims,EVAL_SIZE);timing['preprocessing']=timing.get('preprocessing',0.)+time.monotonic()-t
    def timed(k,fn):
        t=time.monotonic();v=fn();timing[k]=timing.get(k,0.)+time.monotonic()-t;return v
    def both():
        a,b=shared_neck(m['raw'],m['neck_head'],X)
        return a,b,unpack(a,meta,EVAL_SIZE),unpack(b,meta,EVAL_SIZE)
    a,b,raw,neck=timed('shared_backbone_forward_nms',both)
    if verify:
        torch.testing.assert_close(a,single_forward(m['raw'],X),rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(b,single_forward(m['neck_head'],X),rtol=1e-5,atol=1e-5)
    result=dict(raw=raw,neck=neck)
    if controls:
        for k in ('raw','neck_head','larger'):
            q=timed(k,lambda k=k:unpack(single_forward(m[k],X),meta,EVAL_SIZE))
            if k=='larger':result['larger']=q
        for k in ('head','old'):
            def pair(k=k):
                a,b=shared_forward(m['raw'],m[k],X)
                a,b=unpack(a,meta,EVAL_SIZE),unpack(b,meta,EVAL_SIZE)
                return [accept(r,s,.25,.65 if k=='head' else .8) for r,s in zip(a,b)]
            result[k]=timed(k+'_shared',pair)
    return result

def fresh(ident,ids,cohort):
    return dict(identity=ident,ids=ids,cohort=cohort,done={},status='INCOMPLETE',frames=0,gt=0,raw25=dict(tp=0,fp=0,fn=0,gt=0,frames=0),
      single=np.zeros((len(GRID),2),int).tolist(),pair=np.zeros((len(MODES),len(RAW_GRID),len(GRID),2),int).tolist(),counts={},timing={},errors=[])

def add(s,key,tp,fp,n):
    s['counts'][key]=sum_counters((s['counts'].get(key,{}),counts(tp,fp,n,1)))

def group(args):
    role='tune' if args.group in TUNE else 'test' if args.group in TEST else 'stress'
    cal=json.loads(args.calibration.read_text()) if args.calibration else None
    assert (role=='tune')==(cal is None)
    if cal:assert cal['training_sha']==TRAINING_SHA
    m,other=models(args);d,g,file,f=source(args.group,args.seconds)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    identity=dict(group=args.group,role=role,training_sha=TRAINING_SHA,archive=file['checksum'],calibration_sha=digest(cal) if cal else None,commit=os.environ.get('GITHUB_SHA','local'),**other)
    with zipfile.ZipFile(f) as z:
        if d=='IR':gg,info=ir_inventory(z)
        else:gg,info,_=inventory(z,d)
        ordered=select_windows(gg[g],54)
        batches={'tune':ordered[:18]} if role=='tune' else {'replay':ordered[:18],'tail':ordered[36:54]}
        for cohort,chosen in batches.items():
            items=[(digest([p,i]),(p,i)) for p,i in chosen];ids=[v[0] for v in items];assert len(ids)==len(set(ids))
            path=out/cohort/'checkpoint.json'
            candidates=[fresh(identity,ids,cohort)]
            paths=list(args.resume.glob('**/checkpoint.json')) if args.resume and args.resume.exists() else []
            if path.exists():paths.append(path)
            for p in paths:
                x=json.loads(p.read_text())
                if x['identity']==identity and x['ids']==ids and x['cohort']==cohort:
                    assert set(x['done'])<=set(ids) and x['frames']==sum(v=='scored' for v in x['done'].values())
                    candidates.append(x)
            s=max(candidates,key=lambda x:(len(x['done']),x['status']=='COMPLETE'));atomic(path,s)
            if s['status']=='COMPLETE':continue
            if not ids:
                assert cohort=='tail';s['status']='COMPLETE';atomic(path,s);continue
            try:
                todo=[v for v in items if v[0] not in s['done']]
                for k in range(0,len(todo),BATCH):
                    rows,bad=fetch_batch(z,f,info,todo[k:k+BATCH],d);s['done'].update(bad)
                    if rows:
                        pred=predict(m,[r['im'] for r in rows],s['timing'],s['frames']==0,cal is not None)
                        for j,r in enumerate(rows):
                            gt=r['gt'];n=len(gt);p=pred['raw'][j];q=pred['neck'][j];c=image_context(r['im'])
                            raw=p[p[:,4]>=.25];tp,fp=direct_counts(gt,raw)
                            s['raw25']=sum_counters((s['raw25'],counts(tp,fp,n,1)))
                            if cal is None:
                                a,b=grid_counts(gt,p,q,c)
                                s['single']=(np.asarray(s['single'])+a).tolist()
                                s['pair']=(np.asarray(s['pair'])+b).tolist()
                            else:
                                big=pred['larger'][j]
                                fixed=dict(raw25=raw,raw30=p[p[:,4]>=.3],larger25=big[big[:,4]>=.25],larger40=big[big[:,4]>=.4],
                                  old_shared=pred['old'][j],new_shared_head=pred['head'][j],neck65=q[q[:,4]>=.65])
                                # The prior test-derived .1 threshold is a diagnostic
                                # on new tail only, never a calibration candidate.
                                if cohort=='tail':fixed['neck_prior_exploratory10']=q[q[:,4]>=.1]
                                for method,v in cal['methods'].items():fixed[method]=apply(v['rule'],args.group,p,q,c)
                                fixed['selected']=fixed[cal['selected']]
                                for method,v in fixed.items():add(s,method,*direct_counts(gt,v),n)
                            s['done'][r['id']]='scored';s['frames']+=1;s['gt']+=n
                    atomic(path,s);print('TRANSFER_PROGRESS',args.group,cohort,len(s['done']),len(ids),s['frames'],flush=True)
                assert len(s['done'])==len(ids)
                if cohort!='tail':assert s['frames']>0
                s['status']='COMPLETE';atomic(path,s)
                print('TRANSFER_COMPLETE',args.group,cohort,s['frames'],s['gt'],flush=True)
            except Exception as e:
                s['errors'].append(type(e).__name__+': '+str(e)[:300]);atomic(path,s);raise
    f.session.close()

def read_shards(path,groups,cohort):
    found={}
    for p in path.glob('**/checkpoint.json'):
        s=json.loads(p.read_text());g=s['identity']['group']
        if g not in groups or s['cohort']!=cohort or s['status']!='COMPLETE':continue
        assert len(s['done'])==len(s['ids']) and s['frames']==sum(v=='scored' for v in s['done'].values())
        if g in found:
            assert all(s[k]==found[g][k] for k in ('identity','ids','done','raw25','single','pair','counts')),'conflicting shards'
        else:found[g]=s
    assert set(found)==set(groups),('missing complete group',set(groups)-set(found))
    a=[found[g] for g in groups]
    for k in ('role','training_sha','calibration_sha','commit','old_head_sha','old_policy_sha'):
        assert len({s['identity'][k] for s in a})==1
    return a

def summary(shards,cal,groups):
    assert tuple(s['identity']['group'] for s in shards)==groups
    assert all(s['identity']['calibration_sha']==digest(cal) and s['identity']['training_sha']==TRAINING_SHA for s in shards)
    total={};per=[];audit=[]
    for s in shards:
        g=s['identity']['group']
        audit.append(dict(group=g,selected=len(s['ids']),scored=s['frames'],gt=s['gt'],exclusions={id:v for id,v in s['done'].items() if v!='scored'}))
        for m,v in s['counts'].items():
            total[m]=sum_counters((total.get(m,{}),v));per.append(dict(group=g,method=m,**v))
    return dict(totals=total,per_group=per,audit=audit,timing=sum_counters(s['timing'] for s in shards),
      scope='Previously inspected source groups. Tail excludes first 36 of this ordering; possible earlier-sample overlap; not independent railway validation.')

def main():
    torch.set_num_threads(2);cv2.setNumThreads(2)
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('group');a.add_argument('--group',choices=TUNE+TEST+STRESS,required=True);a.add_argument('--weights',type=Path,required=True);a.add_argument('--models',type=Path,required=True);a.add_argument('--old',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--resume',type=Path);a.add_argument('--calibration',type=Path);a.add_argument('--seconds',type=int,default=2000)
    a=sub.add_parser('calibrate');a.add_argument('--shards',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('summarize');a.add_argument('--shards',type=Path,required=True);a.add_argument('--calibration',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--stress',action='store_true')
    a=p.parse_args()
    if a.command=='group':group(a)
    elif a.command=='calibrate':
        c=calibrate(read_shards(a.shards,TUNE,'tune'));atomic(a.output,c);print('TRANSFER_CALIBRATION',json.dumps(c),flush=True)
    else:
        c=json.loads(a.calibration.read_text());g=STRESS if a.stress else TEST
        replay=read_shards(a.shards,g,'replay');tail=read_shards(a.shards,g,'tail')
        assert all(not set(x['ids'])&set(y['ids']) for x,y in zip(replay,tail))
        s=dict(policy=c,replay=summary(replay,c,g),tail=summary(tail,c,g))
        atomic(a.output,s);print('TRANSFER_SUMMARY',json.dumps(s),flush=True)
if __name__=='__main__':main()
