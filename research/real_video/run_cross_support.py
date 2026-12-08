"""Validation-only cross-head support experiment, with frozen pretrained
weights and previous calibration groups. Exploratory RGB re-evaluation and
separate thermal stress check. No sealed test access, no raw export.
"""
import argparse,json,hashlib,time,re,zipfile
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_frozen_external import get_record,decode
from run_tone_mrsi import RespectfulZip
from run_mrsi import read_label
from run_remaining_groups import inventory,select_windows,baseline_predictions,fixed_methods,LARGE_SHA
from recover_metro_dimensions import resolve_annotation
from run_dual_head import direct_counts
from dual_infer import Detector
from cross_support import MODES,GRID,prepare,gate
from audit_mrsi import RECORD
TUNE={'F':{'7.19','7.24'},'M':{'20201106','20210115'}}
TEST={'F':{'7.11','7.28','7.31','8.6'},'M':{'20201112','20201113','20210226'}}
RGB_N=18
IR_N=18

def ir_inventory(z):
    info={x.filename:x for x in z.infolist() if not x.is_dir()}
    gg=defaultdict(list)
    for p in sorted(info):
        if '/Dataset_i/Infrared/Obstacle/' not in p or '/label/' not in p or not p.endswith('.json'):continue
        m=re.match(r'(20[0-9]{6})',PurePosixPath(p).stem)
        im=p.replace('/label/','/image/')[:-5]+'.png'
        if m and im in info:gg[m.group(1)].append((p,im))
    return gg,info

def acquire(file,domain,det,large,policy,out):
    f=RespectfulZip(file['links'].get('content') or file['links']['self'])
    rows=[];audit=dict(domain=domain,groups={},errors=[],checksum=file.get('checksum'))
    with zipfile.ZipFile(f) as z:
        if domain=='IR':
            gg,info=ir_inventory(z);roles={g:'stress' for g in gg}
        else:
            gg,info,_=inventory(z,domain);roles={g:'tune' for g in TUNE[domain]};roles.update({g:'test' for g in TEST[domain]})
        audit['inventory']={g:len(v) for g,v in sorted(gg.items())}
        for g,role in sorted(roles.items()):
            # Fixed selection independent of labels/predictions, source-prefix balanced.
            chosen=select_windows(gg[g],IR_N if domain=='IR' else RGB_N)
            name=domain+':'+g;ga=dict(role=role,selected=len(chosen),complete=0,gt=0,ambiguous=0)
            audit['groups'][name]=ga
            for k in range(0,len(chosen),4):
                batch=chosen[k:k+4];records=[]
                try:f.prefetch(z,[info[p] for p,i in batch]+[info[i] for p,i in batch])
                except Exception as e:audit['errors'].append(dict(group=name,stage='prefetch',error=str(e)[:160]))
                for p,i in batch:
                    try:
                        a=decode(z,i)
                        if domain=='F':
                            gt,n,size=read_label(z.read(p))
                            if (gt[:,6]<=0).any():ga['ambiguous']+=1;continue
                            if (a.shape[1],a.shape[0])!=size:raise ValueError('dimension mismatch')
                        else:
                            a,gt,meta,status=resolve_annotation(z.read(p),a,i)
                            if status=='ambiguous_person':ga['ambiguous']+=1;continue
                            if a is None:raise ValueError(status)
                        records.append((a,gt))
                    except Exception as e:audit['errors'].append(dict(group=name,stage='image_label',error=str(e)[:160]))
                if not records:continue
                ps=baseline_predictions(det,large,[a for a,gt in records])
                for j,(a,gt) in enumerate(records):
                    p={m:v[j] for m,v in ps.items()}
                    q=fixed_methods(p,policy)
                    # Preserve each comparison's raw predictions internally
                    # only; report aggregate metrics.
                    rows.append(dict(group=name,role=role,domain=domain,gt=gt,p=p,controls=q))
                    ga['complete']+=1;ga['gt']+=len(gt)
            audit['range_bytes']=f.received
            (out/(domain+'_audit.json')).write_text(json.dumps(audit,indent=2))
            print('SUPPORT_GROUP',name,json.dumps(ga),flush=True)
    return rows,audit

def calibrate(rows):
    tune=[r for r in rows if r['role']=='tune']
    groups=sorted({r['group'] for r in tune})
    # Require original tune group coverage and at least one GT per domain.
    assert set(groups)=={'F:'+g for g in TUNE['F']}|{'M:'+g for g in TUNE['M']}
    assert all(sum(len(r['gt']) for r in tune if r['domain']==d)>0 for d in ('F','M'))
    ix={g:i for i,g in enumerate(groups)}
    caps=np.zeros(len(groups),int)
    for r in tune:caps[ix[r['group']]]+=direct_counts(r['gt'],r['controls']['raw'])[1]
    result={};best={}
    for mode in MODES:
        counts=np.zeros((len(groups),len(GRID),len(GRID),2),int)
        for r in tune:
            p=prepare(r['p']['raw'],r['p']['head'],mode)
            for i,a in enumerate(GRID):
                for j,b in enumerate(GRID):
                    counts[ix[r['group']],i,j]+=direct_counts(r['gt'],gate(p,a,b))
        feasible=(counts[:,:,:,1]<=caps[:,None,None]).all(axis=0)
        totals=counts.sum(axis=0)
        # Optimize TP, then FP, then stricter thresholds. Every method can
        # disable additions, hence zero added FP feasibility is guaranteed.
        x,y=max(map(tuple,np.argwhere(feasible)),key=lambda k:(totals[k][0],-totals[k][1],GRID[k[0]]+GRID[k[1]],GRID[k[0]],GRID[k[1]]))
        best[mode]=(GRID[x],GRID[y])
        result[mode]=dict(thresholds=list(best[mode]),tp=int(totals[x,y,0]),fp=int(totals[x,y,1]),per_group=[dict(group=g,tp=int(counts[k,x,y,0]),fp=int(counts[k,x,y,1]),cap=int(caps[k])) for k,g in enumerate(groups)])
    # Prefer simplest independent acceptance on ties. The selected mode is
    # determined before test or IR metric calculation.
    chosen=max(MODES,key=lambda m:(result[m]['tp'],-result[m]['fp'],-MODES.index(m)))
    return dict(selected=chosen,modes=result,grid=list(GRID),groups=groups),best

def evaluate(rows,cal,best):
    counts=defaultdict(Counter)
    methods=('raw','raw_tuned','head','shared_head','larger','larger25','raw1280_25','pretrained_ensemble')
    for r in rows:
        gt=r['gt'];q={m:r['controls'][m] for m in methods}
        for mode in MODES:q['support_'+mode]=gate(prepare(r['p']['raw'],r['p']['head'],mode),*best[mode])
        q['selected']=q['support_'+cal['selected']]
        for m,v in q.items():
            tp,fp=map(int,direct_counts(gt,v));n=len(gt)
            counts[r['role'],r['group'],m].update(dict(tp=tp,fp=fp,fn=n-tp,gt=n,frames=1))
    per=[dict(role=r,group=g,method=m,**dict(c)) for (r,g,m),c in sorted(counts.items())]
    totals=defaultdict(Counter)
    for a in per:
        totals[a['role'],a['method']].update({k:a[k] for k in ('tp','fp','fn','gt','frames')})
    return dict(calibration=cal,per_group=per,totals=[dict(role=r,method=m,**dict(c)) for (r,m),c in sorted(totals.items())],scope='RGB groups previously inspected; IR different sensor, same dataset, no independent RGB validation. Fixed selection by tune group only; all comparisons reported.')

def main(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);cv2.setNumThreads(2);start=time.monotonic()
    det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json')
    policy=det.spec['policy']['0.01'];assert policy['thresholds']['shared_head']==[.25,.8]
    large=YOLO('yolov8s.pt').model.float().eval()
    assert hashlib.sha256(Path('yolov8s.pt').read_bytes()).hexdigest()==LARGE_SHA
    files={f['key']:f for f in get_record(RECORD)['files']}
    rows=[];audits=[]
    for d,name in [('F','Freight Rail.zip'),('M','Metro.zip')]:
        r,a=acquire(files[name],d,det,large,policy,out);rows+=r;audits.append(a)
    cal,best=calibrate(rows);(out/'calibration.json').write_text(json.dumps(cal,indent=2));print('SUPPORT_CALIBRATION',json.dumps(cal),flush=True)
    s=evaluate(rows,cal,best);s['audit']=audits
    (out/'rgb_summary.json').write_text(json.dumps(s,indent=2));print('SUPPORT_RGB',json.dumps({k:v for k,v in s.items() if k!='audit'}),flush=True)
    # Thermal is a separate stress test, not a basis for RGB tuning.
    try:
        r,a=acquire(files['Metro.zip'],'IR',det,large,policy,out)
        if r:
            x=evaluate(r,cal,best);x['audit']=a
            (out/'ir_summary.json').write_text(json.dumps(x,indent=2));print('SUPPORT_IR',json.dumps({k:v for k,v in x.items() if k!='audit'}),flush=True)
        else:raise RuntimeError('no eligible thermal frames')
    except Exception as e:
        (out/'ir_error.json').write_text(json.dumps(dict(error=type(e).__name__+': '+str(e)[:300]),indent=2))
        print('SUPPORT_IR_ERROR',str(e)[:300],flush=True)
    print('SUPPORT_RUNTIME',time.monotonic()-start,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
