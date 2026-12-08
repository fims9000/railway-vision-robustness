"""Frozen shared-head evaluation on all remaining training/tuning-disjoint MRSI groups.
Never learns, changes thresholds, or touches the sealed OSDaR23 test.
"""
import argparse,hashlib,json,re,time,zipfile
from pathlib import Path,PurePosixPath
from collections import defaultdict,Counter
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_frozen_external import get_record,decode
from run_tone_mrsi import RespectfulZip
from run_mrsi import read_label
from run_bounded_mrsi import parse_metro,pack
from run_motion import prefix,at,pick,aggregate
from run_dual_head import direct_counts,unpack_flip
from dual_infer import Detector,prepare
from dual_head import shared_forward,single_forward,unpack,accept
from audit_mrsi import RECORD
FIT_TUNE={'F':{'7.12','8.3','7.13','7.8','7.24','7.19'},'M':{'20201120','20201224','20210305','20201106','20210115'}}
PREVIOUS_FULL_OR_TINY={'F':{'8.1','8.5'},'M':{'20210313'}}
EXPECTED={'F':{'7.11','7.28','7.31','8.6'},'M':{'20201112','20201113','20210226'}}
LIMIT=36
LARGE_SHA='1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a'
def key(x):return hashlib.sha256(('remaining-heldout-v1:'+str(x)).encode()).hexdigest()

def select_windows(pairs,limit=LIMIT):
    """Image selection only by source prefix and filename, no label classes."""
    by=defaultdict(list)
    for p,im in pairs:
        stem=PurePosixPath(im).stem
        pre=stem.rsplit('_',1)[0]
        by[str(PurePosixPath(im).parent)+'/'+pre].append((p,im))
    seqs=sorted(by,key=key)
    queues={s:sorted(by[s],key=lambda x:key(x[0])) for s in seqs}
    result=[]
    while len(result)<limit and any(queues.values()):
        for s in seqs:
            if queues[s] and len(result)<limit:result.append(queues[s].pop(0))
    return result

def inventory(z,domain):
    info={x.filename:x for x in z.infolist() if not x.is_dir()}
    pat='/Dataset_1/Obstacle/' if domain=='F' else '/Dataset_i/Visible/Obstacle/'
    ext='.xml' if domain=='F' else '.json'
    groups=defaultdict(list);errors=Counter()
    for p in sorted(info):
        if pat not in p or '/label/' not in p or not p.endswith(ext):continue
        m=re.fullmatch(r'(.+)_([0-9]+)',PurePosixPath(p).stem)
        if not m:errors['invalid_name']+=1;continue
        pref=m.group(1)
        g='.'.join(pref.split('_')[0].split('.')[:2]) if domain=='F' else pref[:8]
        im=p.replace('/label/','/image/')[:-len(ext)]+'.png'
        if im not in info:errors['missing_image']+=1;continue
        groups[g].append((p,im))
    eligible=set(groups)-FIT_TUNE[domain]-PREVIOUS_FULL_OR_TINY[domain]
    assert eligible==EXPECTED[domain],('unexpected inventory',sorted(eligible))
    return groups,info,errors

def baseline_predictions(det,large,images):
    X,m=prepare(images,det.size)
    a,b=shared_forward(det.base,det.adapted,X)
    raw,head=unpack(a,m,det.size),unpack(b,m,det.size)
    big=unpack(single_forward(large,X),m,det.size)
    Y,mm=prepare(images,1280);hi=unpack(single_forward(det.base,Y),mm,1280)
    flip=unpack_flip(single_forward(det.base,X.flip(-1)),m,det.size)
    return dict(raw=raw,head=head,larger=big,raw1280=hi,flip=flip)

def fixed_methods(p,policy):
    cut=lambda a,t:a[a[:,4]>=t]
    t=policy['thresholds']
    return dict(raw=cut(p['raw'],.25),raw_tuned=cut(p['raw'],t['raw'][0]),
        head=cut(p['head'],t['head'][0]),head25=cut(p['head'],.25),
        shared_head=accept(p['raw'],p['head'],*t['shared_head']),
        equal_head=accept(p['raw'],p['head'],*t['equal_head']),
        larger=cut(p['larger'],t['larger'][0]),larger25=cut(p['larger'],.25),
        raw1280=cut(p['raw1280'],t['raw1280'][0]),raw1280_25=cut(p['raw1280'],.25),
        flip_ensemble=accept(p['raw'],p['flip'],*t['flip_ensemble']),
        pretrained_ensemble=accept(p['raw'],p['larger'],*t['pretrained_ensemble']))

def score_curves(gt,p,g):
    curves={}
    for m in ('raw','head','larger','raw1280'):
        q=p[m];b=pack([gt],[q],[q[:,4]],g,g,'test')
        curves[m]=prefix(b,b['score'])
    return curves

def summary(counts,rows,curves):
    totals=defaultdict(Counter)
    for (g,m),v in counts.items():totals[m].update(v)
    per=[dict(group=g,method=m,**dict(v)) for (g,m),v in sorted(counts.items())]
    front=[];groups=sorted({r['scene'] for r in rows})
    for g in ['all',*groups]:
        ids=[i for i,r in enumerate(rows) if g=='all' or r['scene']==g]
        cap=sum(rows[i]['base_fp'] for i in ids)
        sub=[dict(r,role='test' if i in ids else 'other') for i,r in enumerate(rows)]
        for m in ('raw','head','larger','raw1280'):
            t,tp,fp=pick(aggregate(sub,curves,m,'test'),cap)
            front.append(dict(group=g,method=m,cap=cap,tp=int(tp),fp=int(fp),threshold=float(t)))
    gain_groups=[]
    for g in groups:
        a=counts[g,'raw'];b=counts[g,'shared_head']
        if b['tp']>a['tp'] and b['fp']<=a['fp']:gain_groups.append(g)
    return dict(totals=[dict(method=m,**dict(v)) for m,v in sorted(totals.items())],per_group=per,
                matched_fp_single_source=front,gain_groups=gain_groups,frames=len(rows),groups=len(groups))

def main(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);cv2.setNumThreads(2);start=time.monotonic()
    det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json')
    policy=det.spec['policy']['0.01'];assert policy['thresholds']['shared_head']==[.25,.8]
    large=YOLO('yolov8s.pt').model.float().eval()
    assert hashlib.sha256(Path('yolov8s.pt').read_bytes()).hexdigest()==LARGE_SHA
    rec=get_record(RECORD);name='Freight Rail.zip' if args.domain=='F' else 'Metro.zip'
    file=next(f for f in rec['files'] if f['key']==name)
    f=RespectfulZip(file['links'].get('content') or file['links']['self'])
    audit=dict(domain=args.domain,source=RECORD,checksum=file.get('checksum'),groups={},errors=[])
    counts=defaultdict(Counter);rows=[];curves={};times=Counter()
    with zipfile.ZipFile(f) as z:
        groups,info,errors=inventory(z,args.domain)
        audit['inventory']={g:len(v) for g,v in sorted(groups.items())};audit['name_errors']=dict(errors)
        for g in sorted(EXPECTED[args.domain]):
            selected=select_windows(groups[g]);gn=args.domain+':'+g
            audit['groups'][gn]=dict(eligible=len(groups[g]),selected=len(selected),completed=0,ambiguous=0,gt=0)
            ga=audit['groups'][gn]
            for start_i in range(0,len(selected),6):
                batch=selected[start_i:start_i+6];usable=[]
                try:f.prefetch(z,[info[p] for p,im in batch])
                except Exception as e:audit['errors'].append(dict(group=gn,stage='label_prefetch',error=str(e)[:160]))
                for p,im in batch:
                    try:
                        if args.domain=='F':gt,n,size=read_label(z.read(p))
                        else:gt,n,size,_=parse_metro(z.read(p))
                        if (gt[:,6]<=0).any():ga['ambiguous']+=1;continue
                        usable.append((im,gt,size))
                    except Exception as e:audit['errors'].append(dict(group=gn,stage='label',error=str(e)[:160]))
                try:f.prefetch(z,[info[im] for im,gt,size in usable])
                except Exception as e:audit['errors'].append(dict(group=gn,stage='image_prefetch',error=str(e)[:160]))
                records=[]
                for im,gt,size in usable:
                    try:
                        image=decode(z,im)
                        if (image.shape[1],image.shape[0])!=size:raise ValueError('image label dimensions')
                        records.append((image,gt))
                    except Exception as e:audit['errors'].append(dict(group=gn,stage='image',error=str(e)[:160]))
                if not records:continue
                t=time.monotonic();ps=baseline_predictions(det,large,[im for im,gt in records]);times['all_inference']+=time.monotonic()-t
                for j,(im,gt) in enumerate(records):
                    p={m:a[j] for m,a in ps.items()};methods=fixed_methods(p,policy)
                    n=len(gt);i=len(rows);bt,bf=direct_counts(gt,methods['raw'])
                    rows.append(dict(scene=gn,role='test',gt=n,base_tp=int(bt),base_fp=int(bf)))
                    for m,c in score_curves(gt,p,gn).items():curves[i,m]=c
                    for m,v in methods.items():
                        tp,fp=map(int,direct_counts(gt,v))
                        counts[gn,m].update(dict(tp=tp,fp=fp,fn=n-tp,gt=n,frames=1))
                    ga['completed']+=1;ga['gt']+=n
                print('GROUP_PROGRESS',gn,ga['completed'],ga['selected'],flush=True)
            print('GROUP_COMPLETE',gn,json.dumps(ga),flush=True)
            audit['range_bytes']=f.received
            (out/'audit.json').write_text(json.dumps(audit,indent=2))
    assert rows
    s=summary(counts,rows,curves);s.update(domain=args.domain,policy=policy,audit=audit,times=dict(times),seconds=time.monotonic()-start,scope='training and tuning group disjoint; previously examined source groups, potentially overlapping previous evaluation frames; fixed policy; no independent dataset claim')
    (out/'summary.json').write_text(json.dumps(s,indent=2));print('HELDOUT_SUMMARY',json.dumps(s),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--domain',choices=['F','M'],required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
