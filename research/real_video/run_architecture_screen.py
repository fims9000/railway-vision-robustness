"""Train once on the same local MRSI images, then evaluate resumable groups.
Only model weights, aggregate metrics, and hashes leave the runner.
"""
import argparse,hashlib,json,os,shutil,time,zipfile
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_support_shard import DeadlineZip,sha
from run_cross_support import ir_inventory
from run_frozen_external import get_record,decode
from run_remaining_groups import inventory,select_windows,LARGE_SHA
from run_mrsi import read_label
from recover_metro_dimensions import resolve_annotation
from audit_mrsi import RECORD
from dual_infer import Detector,prepare
from run_motion import SHA
from architecture_screen import *
from architecture_aggregate import choose,summarize,counts,sum_counters
from support_shards import atomic,digest

def source(group,seconds):
    d,g=group.split(':')
    name='Freight Rail.zip' if d=='F' else 'Metro.zip'
    file=next(f for f in get_record(RECORD)['files'] if f['key']==name)
    f=DeadlineZip(file['links'].get('content') or file['links']['self'],time.monotonic()+seconds)
    return d,g,file,f

def inventory_for(z,d,g,limit):
    if d=='IR':gg,info=ir_inventory(z)
    else:gg,info,_=inventory(z,d)
    assert g in gg,('source group absent',g)
    chosen=select_windows(gg[g],limit)
    ids=[digest([p,i]) for p,i in chosen];assert len(set(ids))==len(ids) and ids
    return info,list(zip(ids,chosen))

def fetch_batch(z,f,info,batch,d):
    f.remaining()
    f.prefetch(z,[info[p] for id,(p,i) in batch]+[info[i] for id,(p,i) in batch])
    good=[];bad={}
    for id,(p,i) in batch:
        raw=z.read(p);im=decode(z,i)
        if d=='F':
            gt,_,size=read_label(raw)
            if (gt[:,6]<=0).any():bad[id]='ambiguous_person';continue
            if (im.shape[1],im.shape[0])!=size:bad[id]='dimension_mismatch';continue
        else:
            im,gt,_,status=resolve_annotation(raw,im,i)
            if im is None:bad[id]=status;continue
        good.append(dict(id=id,im=im,gt=gt))
    # Raw bytes remain only in the current runner; no retained range cache
    # after processing a batch. All reads above are verified by ZIP CRC.
    f.blocks.clear()
    return good,bad

def acquire_fit(out,seconds):
    data=[];audit={}
    for group in FIT:
        d,g,file,f=source(group,seconds)
        rec=dict(checksum=file['checksum'],selected=[],done={},frames=0,gt=0,identity=[],errors=[])
        audit[group]=rec
        try:
            with zipfile.ZipFile(f) as z:
                info,chosen=inventory_for(z,d,g,12)
                rec['selected']=[id for id,_ in chosen]
                for k in range(0,len(chosen),BATCH):
                    rows,bad=fetch_batch(z,f,info,chosen[k:k+BATCH],d);rec['done'].update(bad)
                    for r in rows:
                        rec['done'][r['id']]='scored';rec['frames']+=1;rec['gt']+=len(r['gt'])
                        rec['identity'].append(dict(id=r['id'],image_sha=hashlib.sha256(r['im'].tobytes()).hexdigest(),shape=list(r['im'].shape),label_sha=hashlib.sha256(r['gt'].tobytes()).hexdigest()))
                        data.append(r)
                    rec['range_bytes']=f.received;atomic(out/'acquisition.json',audit)
                    print('ARCH_FIT_ACQUIRE',group,len(rec['done']),len(chosen),flush=True)
                assert len(rec['done'])==len(rec['selected']) and rec['frames']>0
        except Exception as e:
            rec['errors'].append(type(e).__name__+': '+str(e)[:300]);atomic(out/'acquisition.json',audit);raise
        finally:f.session.close()
    assert all(sum(v['gt'] for g,v in audit.items() if g.startswith(d+':'))>0 for d in ('F','M'))
    # Exclude timing/error data from training identity.
    manifest=dict(groups=list(FIT),selection='remaining-heldout-v1/12',base_sha=SHA,train_size=TRAIN_SIZE,epochs=EPOCHS,batch=BATCH,seed=42,
        commit=os.environ.get('GITHUB_SHA','local'),groups_data={g:{k:v[k] for k in ('checksum','selected','done','identity','frames','gt')} for g,v in audit.items()})
    return data,manifest

def train(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True);(out/'weights').mkdir(exist_ok=True)
    assert sha(args.weights)==SHA
    base=YOLO(str(args.weights)).model.float().eval()
    fit,manifest=acquire_fit(out,args.seconds)
    state=dict(manifest=manifest,training_id=digest(manifest),models={},status='INCOMPLETE')
    # Resume completed model weights only when all fit sample identities and
    # experiment configuration are exactly identical. Raw images not exported.
    candidates=list(args.resume.glob('**/fit_state.json')) if args.resume and args.resume.exists() else []
    for path in candidates:
        old=json.loads(path.read_text())
        if old.get('training_id')!=state['training_id'] or old.get('manifest')!=manifest:continue
        for kind,m in old.get('models',{}).items():
            w=path.parent/'weights'/(kind+'.pt')
            if kind not in TRAINED or not w.is_file() or sha(w)!=m['sha256']:continue
            if kind in state['models']:assert state['models'][kind]['sha256']==m['sha256'],'conflicting fit weights'
            else:shutil.copyfile(w,out/'weights'/(kind+'.pt'));state['models'][kind]=m
    atomic(out/'fit_state.json',state)
    for kind in TRAINED:
        if kind in state['models']:continue
        model,meta=train_model(base,kind,fit)
        w=out/'weights'/(kind+'.pt')
        torch.save(model.state_dict(),w)
        reopened,_=make_model(base,kind)
        reopened.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True)
        X,_=prepare([fit[0]['im']],128)
        torch.testing.assert_close(single_forward(model,X),single_forward(reopened,X),rtol=1e-5,atol=1e-5)
        meta['sha256']=sha(w);meta['reopen_verified']=True
        state['models'][kind]=meta;atomic(out/'fit_state.json',state)
        print('ARCH_MODEL',json.dumps(meta),flush=True)
        del model,reopened
    assert set(state['models'])==set(TRAINED)
    assert len({m['steps'] for m in state['models'].values()})==1
    state['status']='COMPLETE';atomic(out/'fit_state.json',state)
    print('ARCH_FIT',json.dumps(dict(frames=len(fit),gt=sum(len(r['gt']) for r in fit),groups=list(FIT),training_id=state['training_id'],models=state['models'])),flush=True)

def load_models(args):
    p=args.models;state=json.loads((p/'fit_state.json').read_text())
    assert state['status']=='COMPLETE' and state['manifest']['base_sha']==SHA
    assert state['manifest']['commit']==os.environ.get('GITHUB_SHA','local')
    assert set(state['models'])==set(TRAINED) and sha(args.weights)==SHA
    base=YOLO(str(args.weights)).model.float().eval()
    large=YOLO('yolov8s.pt').model.float().eval();assert sha('yolov8s.pt')==LARGE_SHA
    models={'raw':base,'larger':large,'raw1280':base}
    for kind in TRAINED:
        m,_=make_model(base,kind);w=p/'weights'/(kind+'.pt')
        assert sha(w)==state['models'][kind]['sha256'];m.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True)
        models[kind]=m.eval()
    for m in PAIRS.values():verify_backbone(base,models[m])
    old=Detector(args.weights,args.old/'specialist_head.pt',args.old/'policy.json')
    assert old.size==EVAL_SIZE and old.spec['policy']['0.01']['thresholds']['shared_head']==[.25,.8]
    verify_backbone(base,old.adapted)
    return models,old,state

def predict(models,old,rows,timing,verify=False):
    ims=[r['im'] for r in rows]
    t=time.monotonic();X,meta=prepare(ims,EVAL_SIZE);Y,hi_meta=prepare(ims,1280);timing['preprocessing']=timing.get('preprocessing',0.)+time.monotonic()-t
    preds={};diags={}
    for m in SINGLE:
        data,mm,size=(Y,hi_meta,1280) if m=='raw1280' else (X,meta,EVAL_SIZE)
        t=time.monotonic();p=single_forward(models[m],data);boxes=unpack(p,mm,size);timing[m]=timing.get(m,0.)+time.monotonic()-t
        preds[m]=boxes
        diags[m]=[dense_diagnostic(p[j],r['gt'],boxes[j],mm[j],size) for j,r in enumerate(rows)]
    for m,kind in [*PAIRS.items(),('old_shared','old')]:
        secondary=old.adapted if kind=='old' else models[kind]
        t=time.monotonic();a,b=shared_forward(models['raw'],secondary,X);a,b=unpack(a,meta,EVAL_SIZE),unpack(b,meta,EVAL_SIZE)
        if kind=='old':preds[m]=[accept(v,w,.25,.8) for v,w in zip(a,b)]
        else:preds[m]=b
        timing[m]=timing.get(m,0.)+time.monotonic()-t
        if verify:
            for v,w in zip(a,preds['raw']):np.testing.assert_allclose(v,w,rtol=1e-5,atol=1e-5)
            if kind!='old':
                for v,w in zip(b,preds[kind]):np.testing.assert_allclose(v,w,rtol=1e-5,atol=1e-5)
    return preds,diags

def fresh(identity,ids):
    return dict(identity=identity,ids=ids,done={},status='INCOMPLETE',frames=0,gt=0,raw25=dict(tp=0,fp=0,fn=0,gt=0,frames=0),grid={m:np.zeros((len(GRID),2),int).tolist() for m in METHODS},counts={},diagnostics={},timing={},errors=[])
def merge_count(state,key,ct):
    state[key]=sum_counters((state.get(key,{}),ct))

def group(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True);path=out/'checkpoint.json'
    stage='tune' if args.group in TUNE else 'test' if args.group in TEST else 'stress'
    assert args.group in TUNE+TEST+STRESS
    models,old,training=load_models(args);training_sha=digest(training)
    cal=json.loads(args.calibration.read_text()) if args.calibration else None
    assert (stage=='tune')==(cal is None)
    if cal:assert cal['training_sha']==training_sha
    d,g,file,f=source(args.group,args.seconds)
    ident=dict(stage=stage,group=args.group,training_sha=training_sha,archive=file['checksum'],calibration_sha=digest(cal) if cal else None,commit=os.environ.get('GITHUB_SHA','local'))
    with zipfile.ZipFile(f) as z:
        info,chosen=inventory_for(z,d,g,18);ids=[id for id,_ in chosen];valid=[fresh(ident,ids)]
        paths=list(args.resume.glob('**/checkpoint.json')) if args.resume and args.resume.exists() else []
        if path.exists():paths.append(path)
        for p in paths:
            x=json.loads(p.read_text())
            if x.get('identity')==ident and x.get('ids')==ids:
                assert set(x['done'])<=set(ids) and x['frames']==sum(v=='scored' for v in x['done'].values())
                valid.append(x)
        x=max(valid,key=lambda v:(len(v['done']),v['status']=='COMPLETE'));atomic(path,x)
        if x['status']=='COMPLETE':return
        try:
            todo=[(id,p) for id,p in chosen if id not in x['done']]
            for k in range(0,len(todo),BATCH):
                rows,bad=fetch_batch(z,f,info,todo[k:k+BATCH],d)
                x['done'].update(bad)
                if rows:
                    preds,diag=predict(models,old,rows,x['timing'],verify=x['frames']==0)
                    for j,r in enumerate(rows):
                        gt=r['gt'];n=len(gt);p={m:v[j] for m,v in preds.items()};raw=p['raw']
                        tp,fp=direct_counts(gt,raw[raw[:,4]>=.25])
                        x['raw25']=sum_counters((x['raw25'],counts(tp,fp,n,1)))
                        for m in METHODS:
                            a=threshold_grid(m,raw,p[m],gt)
                            x['grid'][m]=(np.asarray(x['grid'][m])+a).tolist()
                        for m in SINGLE:merge_count(x['diagnostics'],m,diag[m][j])
                        if cal:
                            q={'raw25':raw[raw[:,4]>=.25],'larger25':p['larger'][p['larger'][:,4]>=.25],
                               'raw1280_25':p['raw1280'][p['raw1280'][:,4]>=.25]}
                            for m in METHODS:
                                threshold=cal['methods'][m]['threshold']
                                q[m]=fixed_boxes(m,raw,p[m],threshold)
                            q['selected']=q[cal['selected']]
                            for m,v in q.items():merge_count(x['counts'],m,counts(*direct_counts(gt,v),n,1))
                        x['done'][r['id']]='scored';x['frames']+=1;x['gt']+=n
                x['range_bytes_this_attempt']=f.received;atomic(path,x)
                print('ARCH_GROUP',args.group,len(x['done']),len(ids),x['frames'],flush=True)
            assert x['frames']>0 and len(x['done'])==len(ids)
            x['status']='COMPLETE';atomic(path,x)
            print('ARCH_COMPLETE',args.group,x['frames'],x['gt'],flush=True)
        except Exception as e:
            x['errors'].append(type(e).__name__+': '+str(e)[:300]);atomic(path,x);raise
        finally:f.session.close()

def read_shards(path,groups,stage):
    found={}
    for p in path.glob('**/checkpoint.json'):
        x=json.loads(p.read_text());i=x['identity'];g=i['group']
        if i['stage']!=stage or g not in groups or x['status']!='COMPLETE':continue
        assert len(x['done'])==len(x['ids']) and x['frames']>0
        if g in found:
            v=found[g];assert all(x[k]==v[k] for k in ('identity','ids','done','grid','counts','diagnostics','raw25')),'conflicting complete shards'
        else:found[g]=x
    assert set(found)==set(groups),('missing complete groups',set(groups)-set(found))
    return [found[g] for g in groups]

def main():
    torch.set_num_threads(2);cv2.setNumThreads(2)
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('train');a.add_argument('--weights',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--resume',type=Path);a.add_argument('--seconds',type=int,default=2000)
    a=sub.add_parser('group');a.add_argument('--group',choices=TUNE+TEST+STRESS,required=True);a.add_argument('--weights',type=Path,required=True);a.add_argument('--models',type=Path,required=True);a.add_argument('--old',type=Path,required=True);a.add_argument('--calibration',type=Path);a.add_argument('--output',type=Path,required=True);a.add_argument('--resume',type=Path);a.add_argument('--seconds',type=int,default=2000)
    a=sub.add_parser('calibrate');a.add_argument('--shards',type=Path,required=True);a.add_argument('--models',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('summarize');a.add_argument('--shards',type=Path,required=True);a.add_argument('--calibration',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--stress',action='store_true')
    a=p.parse_args()
    if a.command=='train':train(a)
    elif a.command=='group':group(a)
    elif a.command=='calibrate':
        state=json.loads((a.models/'fit_state.json').read_text());assert state['status']=='COMPLETE'
        c=choose(read_shards(a.shards,TUNE,'tune'),digest(state));atomic(a.output,c);print('ARCH_CALIBRATION',json.dumps(c),flush=True)
    else:
        c=json.loads(a.calibration.read_text());gs=STRESS if a.stress else TEST
        s=summarize(read_shards(a.shards,gs,'stress' if a.stress else 'test'),c,gs)
        atomic(a.output,s);print('ARCH_SUMMARY',json.dumps(s),flush=True)
if __name__=='__main__':main()
