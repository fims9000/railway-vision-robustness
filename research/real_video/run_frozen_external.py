"""Frozen shared-head external check. Only previously untouched MRSI groups
and original (non-augmented) UAV-RSOD images with verified annotation pairs.
No training or threshold optimization in this run.
"""
import argparse,json,hashlib,time,re,zipfile,copy
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import cv2,numpy as np,requests,torch
from ultralytics import YOLO
from run_tone_mrsi import RespectfulZip
from run_mrsi import read_label
from run_bounded_mrsi import parse_metro
from run_dual_head import direct_counts,unpack_flip
from dual_infer import Detector,prepare
from dual_head import shared_forward,single_forward,unpack,accept
from visual import iou
from audit_mrsi import RECORD
UAV='https://zenodo.org/api/records/12606374'
OLD_F={'7.8','7.11','7.12','7.13','7.19','7.24','7.28','7.31','8.3','8.6'}
OLD_M={'20201106','20201112','20201113','20201120','20201224','20210115','20210226','20210305'}
METHODS=['raw','head','shared_head','larger','raw1280','flip','pretrained_ensemble']
# Fixed earlier policy. The stronger v8s is the validation-selected model.
# Raw .25 remains the primary operational baseline.
TH={'raw':.25,'head':.6568748950958252,'shared_head':(.25,.8),'larger':.3605068624019623,'raw1280':.6885526180267334,'flip':(.25,1.01),'pretrained_ensemble':(.3,.4)}
MAX_PER_GROUP=24
MAX_UAV=120
def key(x):return hashlib.sha256(('frozen-external-v1:'+str(x)).encode()).hexdigest()
def get_record(url):
    r=requests.get(url,timeout=30);r.raise_for_status();rec=r.json()
    lic=rec.get('metadata',{}).get('license',{});lic=lic.get('id','') if isinstance(lic,dict) else str(lic)
    if not any(t in lic.lower() for t in ('cc-by','cc0','creativecommons.org')):
        raise RuntimeError('license not confirmed: '+str(lic))
    return rec
def decode(z,p):
    im=cv2.imdecode(np.frombuffer(z.read(p),np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError('image decode')
    return im

def mrsi(file,out):
    archive=file['key'];freight=archive=='Freight Rail.zip'
    f=RespectfulZip(file['links'].get('content') or file['links']['self'])
    rows=[];stats=dict(archive=archive,groups={},errors=[])
    with zipfile.ZipFile(f) as z:
        info={x.filename:x for x in z.infolist() if not x.is_dir()}
        groups=defaultdict(list)
        pat='/Dataset_1/Obstacle/' if freight else '/Dataset_i/Visible/Obstacle/'
        ext='.xml' if freight else '.json'
        for p in sorted(info):
            if pat not in p or '/label/' not in p or not p.endswith(ext):continue
            stem=PurePosixPath(p).stem
            m=re.fullmatch(r'(.+)_([0-9]+)',stem)
            if not m:continue
            pref=m.group(1)
            g='.'.join(pref.split('_')[0].split('.')[:2]) if freight else pref[:8]
            im=p.replace('/label/','/image/')[:-len(ext)]+'.png'
            if im in info:groups[g].append((p,im))
        stats['inventory']={g:len(v) for g,v in sorted(groups.items())}
        new=sorted(set(groups)-(OLD_F if freight else OLD_M))
        stats['new_groups']=new
        for g in new:
            # Hash-order label inventory, no detector-based selection.
            pool=sorted(groups[g],key=lambda x:key(x[0]))[:48]
            f.prefetch(z,[info[p] for p,i in pool]);pos=[];neg=[];bad=0
            for p,im in pool:
                try:
                    if freight:gt,n,size=read_label(z.read(p))
                    else:gt,n,size,_=parse_metro(z.read(p))
                    if (gt[:,6]<=0).any():bad+=1;continue
                    r=dict(path=im,gt=gt,size=size,group=('F:' if freight else 'M:')+g,source='mrsi_new')
                    (pos if len(gt) else neg).append(r)
                except Exception as e:stats['errors'].append(dict(group=g,stage='label',error=str(e)[:150]))
            selected=pos[:16]+neg[:8];selected+=(pos[16:]+neg[8:])[:max(0,MAX_PER_GROUP-len(selected))]
            f.prefetch(z,[info[r['path']] for r in selected])
            before=len(rows)
            for r in selected:
                try:
                    im=decode(z,r['path'])
                    if (im.shape[1],im.shape[0])!=r['size']:raise ValueError('image label dimensions')
                    rows.append(dict(r,im=im))
                except Exception as e:stats['errors'].append(dict(group=g,stage='image',error=str(e)[:150]))
            stats['groups'][g]=dict(labels_sampled=len(pool),positive=len(pos),negative=len(neg),ambiguous=bad,completed=len(rows)-before)
        stats['range_bytes']=f.received
    (out/('freight_inventory.json' if freight else 'metro_inventory.json')).write_text(json.dumps(stats,indent=2))
    print('EXTERNAL_INVENTORY',json.dumps(stats),flush=True)
    return rows

def uav(out):
    rec=get_record(UAV);files=rec['files']
    f1=next(f for f in files if f['key'].startswith('V1 '));f2=next(f for f in files if f['key'].startswith('V2 '))
    f=RespectfulZip(f1['links'].get('content') or f1['links']['self'])
    g=RespectfulZip(f2['links'].get('content') or f2['links']['self'])
    rows=[];audit=dict(source=UAV,checksums=[f1.get('checksum'),f2.get('checksum')],errors=[])
    with zipfile.ZipFile(f) as z,zipfile.ZipFile(g) as w:
        raw=[a for a in z.infolist() if not a.is_dir() and Path(a.filename).suffix.lower() in ('.jpg','.jpeg','.png','.bmp')]
        # A byte-identical image present in the archive of unaugmented data
        # and a V2 annotation/image pair proves absence of synthetic transform.
        raw_by_crc=defaultdict(list)
        for a in raw:raw_by_crc[(a.CRC,a.file_size)].append(a)
        info={a.filename:a for a in w.infolist() if not a.is_dir()}
        labels=[a for a in info.values() if Path(a.filename).suffix.lower() in ('.xml','.json')]
        images=[a for a in info.values() if Path(a.filename).suffix.lower() in ('.jpg','.jpeg','.png','.bmp')]
        audit['v1_dirs']=dict(Counter(str(PurePosixPath(a.filename).parent) for a in raw))
        audit['v2_dirs']=dict(Counter(str(PurePosixPath(a.filename).parent) for a in info.values()))
        audit['label_examples']=[a.filename for a in labels[:20]]
        lab=defaultdict(list)
        for a in labels:lab[Path(a.filename).stem].append(a)
        pairs=[]
        for a in images:
            q=raw_by_crc[(a.CRC,a.file_size)]
            ll=lab[Path(a.filename).stem]
            if q and len(ll)==1:pairs.append((a,ll[0],q[0]))
        audit['byte_crc_candidates']=len(pairs)
        # Exact byte verification (CRC is only a shortlist). Do not use
        # visually similar or re-encoded images without verified provenance.
        pairs=sorted(pairs,key=lambda v:key(v[0].filename))[:MAX_UAV]
        seen=set();classes=Counter()
        for a,l,orig in pairs:
            try:
                raw=w.read(a);digest=hashlib.sha256(raw).hexdigest()
                if digest in seen:continue
                if raw!=z.read(orig):raise ValueError('not identical original bytes')
                seen.add(digest);im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                if im is None:raise ValueError('decode')
                if l.filename.lower().endswith('.json'):gt,n,size,_=parse_metro(w.read(l))
                else:gt,n,size=read_label(w.read(l))
                classes.update(n)
                if (gt[:,6]<=0).any() or (im.shape[1],im.shape[0])!=size:raise ValueError('ambiguous person or dimensions')
                rows.append(dict(im=im,gt=gt,group='UAV-RSOD',source='uav_original'))
            except Exception as e:audit['errors'].append(dict(error=str(e)[:160]))
        audit.update(verified=len(rows),classes=dict(classes),range_bytes_v1=f.received,range_bytes_v2=g.received)
    (out/'uav_inventory.json').write_text(json.dumps(audit,indent=2));print('UAV_INVENTORY',json.dumps(audit),flush=True)
    return rows

def eval_records(records,det,large,out,source):
    if not records:return dict(source=source,status='NO_ELIGIBLE_IMAGES')
    result=defaultdict(Counter);times=Counter()
    for start in range(0,len(records),4):
        batch=records[start:start+4];ims=[r['im'] for r in batch]
        t=time.monotonic();X,meta=prepare(ims,det.size);times['preprocessing']+=time.monotonic()-t
        t=time.monotonic();a,b=shared_forward(det.base,det.adapted,X);a,b=unpack(a,meta,det.size),unpack(b,meta,det.size)
        q=[accept(p,r,*TH['shared_head']) for p,r in zip(a,b)];times['shared_head']+=time.monotonic()-t
        # Verify the actual deployed CLI path using the saved artifact.
        if start==0:
            cli=det.predict(ims,.01,'shared_head')
            for p,r in zip(q,cli):np.testing.assert_allclose(p,r,rtol=1e-5,atol=1e-5)
        t=time.monotonic();raw=unpack(single_forward(det.base,X),meta,det.size);times['raw']+=time.monotonic()-t
        t=time.monotonic();largep=unpack(single_forward(large,X),meta,det.size);times['larger']+=time.monotonic()-t
        t=time.monotonic();Y,m=prepare(ims,1280);high=unpack(single_forward(det.base,Y),m,1280);times['raw1280']+=time.monotonic()-t
        t=time.monotonic();fl=unpack_flip(single_forward(det.base,X.flip(-1)),meta,det.size);times['flip_extra']+=time.monotonic()-t
        for j,r in enumerate(batch):
            p=dict(raw=raw[j][raw[j][:,4]>=TH['raw']],head=b[j][b[j][:,4]>=TH['head']],shared_head=q[j],larger=largep[j][largep[j][:,4]>=TH['larger']],raw1280=high[j][high[j][:,4]>=TH['raw1280']],flip=accept(raw[j],fl[j],*TH['flip']),pretrained_ensemble=accept(raw[j],largep[j],*TH['pretrained_ensemble']))
            for name,v in p.items():
                tp,fp=direct_counts(r['gt'],v);n=len(r['gt'])
                result[r['group'],name].update(dict(tp=int(tp),fp=int(fp),fn=n-int(tp),gt=n,frames=1))
        print('EXTERNAL_BATCH',source,min(start+4,len(records)),len(records),flush=True)
    per=[dict(group=g,method=m,**dict(x)) for (g,m),x in result.items()]
    totals=[]
    for m in METHODS:
        c=Counter()
        for a in per:
            if a['method']==m:c.update({k:a[k] for k in ('tp','fp','fn','gt','frames')})
        totals.append(dict(method=m,**dict(c)))
    baseline=next(r for r in totals if r['method']=='raw');proposed=next(r for r in totals if r['method']=='shared_head')
    gg=sorted({r['group'] for r in per});gains=0
    for g in gg:
        aa=next(r for r in per if r['group']==g and r['method']=='raw');bb=next(r for r in per if r['group']==g and r['method']=='shared_head')
        gains+=int(bb['tp']>aa['tp'] and bb['fp']<=aa['fp'])
    strong=all(proposed['tp']>=r['tp'] for r in totals if r['method'] in ('larger','raw1280','pretrained_ensemble') and r['fp']<=baseline['fp'])
    passed=bool(proposed['tp']>baseline['tp'] and proposed['fp']<=baseline['fp'] and gains>=2 and strong)
    summary=dict(source=source,frames=len(records),groups=len(gg),totals=totals,per_group=per,times=dict(times),gain_groups=gains,pass_preregistered=passed,scope='frozen policy; no test threshold search; group source identifiers are not proof of independent capture events')
    (out/(source+'_summary.json')).write_text(json.dumps(summary,indent=2));print('FROZEN_SUMMARY',json.dumps(summary),flush=True);return summary

def main(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);cv2.setNumThreads(2)
    assert args.weights.is_file()
    det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json')
    assert det.spec['policy']['0.01']['thresholds']['shared_head']==[.25,.8]
    large=YOLO('yolov8s.pt').model.float().eval()
    status=[]
    try:
        rec=get_record(RECORD);files={f['key']:f for f in rec['files']};rows=[]
        for name in ('Freight Rail.zip','Metro.zip'):
            try:rows+=mrsi(files[name],out)
            except Exception as e:status.append(dict(source=name,status='ACQUISITION_FAILED',error=type(e).__name__+': '+str(e)[:300]))
        status.append(eval_records(rows,det,large,out,'mrsi_new'))
    except Exception as e:status.append(dict(source='mrsi_new',status='FAILED',error=type(e).__name__+': '+str(e)[:300]))
    (out/'status.json').write_text(json.dumps(status,indent=2))
    try:status.append(eval_records(uav(out),det,large,out,'uav_original'))
    except Exception as e:status.append(dict(source='uav_original',status='FAILED',error=type(e).__name__+': '+str(e)[:300]))
    (out/'status.json').write_text(json.dumps(status,indent=2));print('FROZEN_STATUS',json.dumps([{k:v for k,v in x.items() if k not in ('per_group','totals')} for x in status]),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
