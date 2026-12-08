"""Resumable per-group RGB development and fixed test; separate IR stress.
Only fit groups export projected features and binary proxy labels, never
images, GT boxes, candidate coordinates or raw prediction arrays.
"""
import argparse,json,hashlib,time,zipfile,os
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_support_shard import DeadlineZip,sha
from run_cross_support import ir_inventory
from run_frozen_external import get_record,decode
from run_mrsi import read_label
from run_remaining_groups import inventory,select_windows,LARGE_SHA
from recover_metro_dimensions import resolve_annotation
from run_dual_head import direct_counts
from dual_infer import Detector,prepare as input_tensor
from dual_head import single_forward,unpack,accept
from cross_support import prepare as support_prepare,gate as support_gate
from roi_verifier import FIT,TUNE,TEST,STRESS,MODES,GRID,DIM,extract,targets,fit_models,scores,select
from roi_aggregate import choose_calibration,summarize
from support_shards import digest,atomic
from audit_mrsi import RECORD

def role(g):return 'fit' if g in FIT else 'tune' if g in TUNE else 'test' if g in TEST else 'stress'
def fresh(identity,ids):
    return dict(identity=identity,ids=ids,done={},status='INCOMPLETE',frames=0,gt=0,counts={},grid={m:np.zeros((len(GRID),2),int).tolist() for m in MODES} if identity['role']=='tune' else {},features=[],targets=[],errors=[])
def save_counts(x,m,gt,v):
    tp,fp=map(int,v);assert 0<=tp<=gt and fp>=0
    q=x['counts'].setdefault(m,dict(tp=0,fp=0,fn=0,gt=0,frames=0))
    for k,n in dict(tp=tp,fp=fp,fn=gt-tp,gt=gt,frames=1).items():q[k]+=n
def resume_best(paths,identity,ids):
    valid=[fresh(identity,ids)]
    for p in paths:
        x=json.loads(p.read_text())
        if x.get('identity')!=identity or x.get('ids')!=ids:continue
        assert set(x['done'])<=set(ids) and x['frames']==sum(v=='scored' for v in x['done'].values())
        assert len(x['features'])==len(x['targets'])
        valid.append(x)
    return max(valid,key=lambda x:(len(x['done']),x['status']=='COMPLETE'))

def read_shards(path,groups,stage):
    found={}
    for p in path.glob('**/checkpoint.json'):
        x=json.loads(p.read_text());i=x['identity'];g=i['group']
        if i['role']!=stage or g not in groups or x['status']!='COMPLETE':continue
        assert len(x['done'])==len(x['ids']) and x['frames']>0
        if g in found:
            a=found[g];assert all(x[k]==a[k] for k in ('identity','ids','done','counts','grid','features','targets')),'conflicting complete shards '+g
        else:found[g]=x
    assert set(found)==set(groups),('missing complete shards',set(groups)-set(found))
    a=[found[g] for g in groups]
    for k in ('model_sha','policy_sha','trained_sha','calibration_sha','protocol'):
        assert len({x['identity'][k] for x in a})==1,('inconsistent identity',k)
    return a

def controls(row,large,high,policy):
    r,h=row['raw'],row['head'];cut=lambda a,t:a[a[:,4]>=t]
    t=policy['thresholds']
    return dict(raw=cut(r,.25),raw_tuned=cut(r,t['raw'][0]),head=cut(h,t['head'][0]),
      shared_head=accept(r,h,*t['shared_head']),
      support_bonus=support_gate(support_prepare(r,h,'bonus'),.4,.8),
      larger=cut(large,t['larger'][0]),larger25=cut(large,.25),raw1280_25=cut(high,.25),
      pretrained_ensemble=accept(r,large,*t['pretrained_ensemble']))

def run(args):
    torch.set_num_threads(2);cv2.setNumThreads(2);start=time.monotonic()
    out=args.output;out.mkdir(parents=True,exist_ok=True);pout=out/'checkpoint.json'
    stage=role(args.group)
    trained=json.loads(args.trained.read_text()) if args.trained else None
    cal=json.loads(args.calibration.read_text()) if args.calibration else None
    assert (stage=='fit')==(trained is None) and (stage in ('fit','tune'))==(cal is None)
    model_sha=sha(args.artifact/'specialist_head.pt');policy_sha=sha(args.artifact/'policy.json')
    if trained:assert trained['model_sha']==model_sha and trained['policy_sha']==policy_sha
    if cal:assert cal['trained_sha']==digest(trained)
    det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json')
    policy=det.spec['policy']['0.01'];assert policy['thresholds']['shared_head']==[.25,.8]
    large=None
    if stage in ('test','stress'):
        large=YOLO('yolov8s.pt').model.float().eval();assert sha('yolov8s.pt')==LARGE_SHA
    d,g=args.group.split(':');name='Freight Rail.zip' if d=='F' else 'Metro.zip'
    file=next(f for f in get_record(RECORD)['files'] if f['key']==name)
    ident=dict(group=args.group,role=stage,model_sha=model_sha,policy_sha=policy_sha,archive=file['checksum'],trained_sha=digest(trained) if trained else None,calibration_sha=digest(cal) if cal else None,protocol='roi-verifier-v1:'+os.environ.get('GITHUB_SHA','local'))
    f=DeadlineZip(file['links'].get('content') or file['links']['self'],start+args.seconds)
    with zipfile.ZipFile(f) as z:
        if d=='IR':gg,info=ir_inventory(z)
        else:gg,info,_=inventory(z,d)
        assert g in gg,('source group absent',g)
        chosen=select_windows(gg[g],18)
        ids=[digest([p,i]) for p,i in chosen];assert ids and len(ids)==len(set(ids))
        paths=list(args.resume.glob('**/checkpoint.json')) if args.resume and args.resume.exists() else []
        if pout.exists():paths.append(pout)
        x=resume_best(paths,ident,ids);atomic(pout,x)
        if x['status']=='COMPLETE':print('ROI_COMPLETE',args.group,x['frames'],x['gt'],flush=True);return
        try:
            pending=[(id,p,i) for id,(p,i) in zip(ids,chosen) if id not in x['done']]
            for k in range(0,len(pending),4):
                f.remaining();batch=pending[k:k+4]
                f.prefetch(z,[info[p] for id,p,i in batch]+[info[i] for id,p,i in batch])
                ready=[]
                for id,p,i in batch:
                    raw=z.read(p);a=decode(z,i)
                    if d=='F':
                        gt,_,size=read_label(raw)
                        if (gt[:,6]<=0).any():x['done'][id]='ambiguous_person';continue
                        if (a.shape[1],a.shape[0])!=size:x['done'][id]='dimension_mismatch';continue
                    else:
                        a,gt,_,status=resolve_annotation(raw,a,i)
                        if a is None:x['done'][id]=status;continue
                    ready.append((id,a,gt))
                if ready:
                    ims=[a for id,a,gt in ready]
                    rows,X,meta=extract(det,ims)
                    if stage in ('test','stress'):
                        big=unpack(single_forward(large,X),meta,det.size)
                        Y,mm=input_tensor(ims,1280);hi=unpack(single_forward(det.base,Y),mm,1280)
                    for j,(id,a,gt) in enumerate(ready):
                        row=rows[j];n=len(gt)
                        if stage=='fit':
                            x['features'].extend(np.round(row['features'],6).tolist())
                            x['targets'].extend(targets(row['boxes'],gt).tolist())
                        elif stage=='tune':
                            save_counts(x,'raw',n,direct_counts(gt,row['raw'][row['raw'][:,4]>=.25]))
                            ss=scores(row,trained['models'])
                            for m in MODES:
                                v=np.array([direct_counts(gt,select(row['boxes'],ss[m],t)) for t in GRID])
                                x['grid'][m]=(np.asarray(x['grid'][m])+v).tolist()
                        else:
                            q=controls(row,big[j],hi[j],policy);ss=scores(row,trained['models'])
                            for m in MODES:q[m]=select(row['boxes'],ss[m],cal['modes'][m]['threshold'])
                            q['selected']=q[cal['selected']]
                            for m,v in q.items():save_counts(x,m,n,direct_counts(gt,v))
                        x['frames']+=1;x['gt']+=n;x['done'][id]='scored'
                x['range_bytes_this_attempt']=f.received;atomic(pout,x)
                print('ROI_PROGRESS',args.group,len(x['done']),len(ids),x['frames'],flush=True)
            assert len(x['done'])==len(ids) and x['frames']>0
            x['status']='COMPLETE';atomic(pout,x)
            print('ROI_COMPLETE',args.group,x['frames'],x['gt'],len(x['targets']),flush=True)
        except Exception as e:
            x['errors'].append(dict(type=type(e).__name__,message=str(e)[:300]));atomic(pout,x);raise

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('group');a.add_argument('--group',choices=FIT+TUNE+TEST+STRESS,required=True);a.add_argument('--weights',type=Path,required=True);a.add_argument('--artifact',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--trained',type=Path);a.add_argument('--calibration',type=Path);a.add_argument('--resume',type=Path);a.add_argument('--seconds',type=int,default=2000)
    for name in ('fit','calibrate','summarize'):
        b=sub.add_parser(name);b.add_argument('--shards',type=Path,required=True);b.add_argument('--output',type=Path,required=True)
        if name!='fit':b.add_argument('--trained',type=Path,required=True)
        if name=='summarize':b.add_argument('--calibration',type=Path,required=True);b.add_argument('--stress',action='store_true')
    a=p.parse_args()
    if a.command=='group':run(a)
    elif a.command=='fit':
        sh=read_shards(a.shards,FIT,'fit');m=fit_models(sh);m.update(model_sha=sh[0]['identity']['model_sha'],policy_sha=sh[0]['identity']['policy_sha'],fit_frames=sum(x['frames'] for x in sh),fit_gt=sum(x['gt'] for x in sh))
        atomic(a.output,m);print('ROI_FIT',json.dumps({k:v for k,v in m.items() if k!='models'}),flush=True)
    elif a.command=='calibrate':
        m=json.loads(a.trained.read_text());sh=read_shards(a.shards,TUNE,'tune')
        c=choose_calibration(sh,digest(m));atomic(a.output,c);print('ROI_CALIBRATION',json.dumps(c),flush=True)
    else:
        m=json.loads(a.trained.read_text());c=json.loads(a.calibration.read_text());assert c['trained_sha']==digest(m)
        g=STRESS if a.stress else TEST;s=summarize(read_shards(a.shards,g,'stress' if a.stress else 'test'),c,g)
        atomic(a.output,s);print('ROI_SUMMARY',json.dumps(s),flush=True)
if __name__=='__main__':main()
