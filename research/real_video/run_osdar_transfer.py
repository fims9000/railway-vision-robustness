"""Frozen MRSI detector transfer to nonsealed OSDaR23 development sequences.
All data come from official public ZIPs; no model fitting, threshold search or
test access. No source images/labels or per-box predictions exported.
"""
import argparse,hashlib,json,re,time,zipfile
from collections import Counter,defaultdict
from pathlib import Path,PurePosixPath
import cv2,numpy as np,requests,torch
from ultralytics import YOLO
from dual_infer import Detector
from run_remaining_groups import baseline_predictions,fixed_methods,score_curves,summary,LARGE_SHA
from run_dual_head import direct_counts

# All four exact subsequences occur in the repository's train-only proxy
# development manifest; each has ten frames. The original paper's five
# reserved groups and the separate B7 sealed test are NOT accessed.
SEQUENCES=('2_station_berliner_tor_2.1','5_station_bergedorf_5.2','6_station_klein_flottbek_6.1','8_station_altona_8.3')
BASE='https://download.data.fid-move.de/dzsf/osdar23/'
CAM='rgb_highres_center'
MAX_BYTES=1800*1024*1024
MAX_SECONDS=600

def shapes(x):
    return [x] if isinstance(x,dict) else x if isinstance(x,list) else []

def in_camera(s):
    return s.get('coordinate_system')==CAM or str(s.get('name','')).startswith(CAM+'__')

def geometry(obj,w,h):
    data=obj.get('object_data',{})
    boxes=[]
    for s in shapes(data.get('bbox')):
        if not in_camera(s):continue
        v=np.asarray(s['val'],float);assert v.shape==(4,) and np.isfinite(v).all() and (v[2:]>0).all()
        boxes.append(np.r_[v[:2]-v[2:]/2,v[:2]+v[2:]/2])
    if not boxes:
        for s in shapes(data.get('poly2d')):
            if not in_camera(s):continue
            v=np.asarray(s['val'],float).reshape(-1,2);assert len(v)>=3 and np.isfinite(v).all()
            boxes.append(np.r_[v.min(0),v.max(0)])
    if not boxes:return None
    a=np.asarray(boxes);lo=np.maximum(a[:,:2].min(0),0);hi=np.minimum(a[:,2:].max(0),[w,h])
    if np.any(hi<=lo):return None
    return np.r_[lo,hi-lo]

def parse_gt(doc,frame,w,h):
    gt=[];crowd=False
    for uid,obj in frame.get('objects',{}).items():
        typ=doc['objects'][uid]['type']
        if typ not in ('person','crowd'):continue
        box=geometry(obj,w,h)
        if box is None:continue
        if typ=='crowd':crowd=True;continue
        gt.append([0,0,*box,1,1,1.])
    return np.asarray(gt,dtype=float).reshape(-1,9),crowd

def member(info,sequence,uri):
    p=PurePosixPath(str(uri).replace(chr(92),'/').lstrip('/'))
    assert p.parts and '..' not in p.parts and CAM in p.parts
    candidates=[str(p),sequence+'/'+str(p)]
    q=[x for x in candidates if x in info]
    if not q:q=[x for x in info if x.endswith('/'+str(p))]
    if len(set(q))!=1:raise ValueError('image URI not uniquely paired')
    return q[0]

def download(url,p,audit):
    start=time.monotonic();n=0;h=hashlib.sha256()
    # Ordinary official download only. Never bypass challenge, authentication,
    # server limits, or pretend an incomplete archive is valid.
    with requests.get(url,stream=True,timeout=(20,60),headers={'Accept-Encoding':'identity'}) as r:
        audit['http_status']=r.status_code;r.raise_for_status()
        if 'html' in r.headers.get('Content-Type','').lower():raise RuntimeError('HTML/access page rather than archive')
        size=int(r.headers.get('Content-Length') or 0);audit['declared_bytes']=size
        if size>MAX_BYTES:raise RuntimeError('archive exceeds transfer budget')
        with p.open('wb') as f:
            for chunk in r.iter_content(2**20):
                if not chunk:continue
                n+=len(chunk);audit['received_bytes']=n
                if n>MAX_BYTES or time.monotonic()-start>MAX_SECONDS:raise RuntimeError('transfer limit')
                if n==len(chunk) and not chunk.startswith(b'PK'):raise RuntimeError('not ZIP')
                h.update(chunk);f.write(chunk)
        if size and size!=n:raise RuntimeError('incomplete transfer')
    assert zipfile.is_zipfile(p),'invalid ZIP'
    audit['sha256']=h.hexdigest()

def load(p,seq,audit):
    records=[]
    with zipfile.ZipFile(p) as z:
        info={x.filename:x for x in z.infolist() if not x.is_dir()}
        labels=[x for x in info if PurePosixPath(x).name==seq+'_labels.json']
        assert len(labels)==1,('missing or ambiguous label file',len(labels))
        doc=json.loads(z.read(labels[0]).decode('utf-8-sig'))['openlabel']
        frames=doc['frames'];assert len(frames)==10,('expected development sequence 10 frames',len(frames))
        audit['eligible']=len(frames);audit['crowd_excluded']=0
        seen=set()
        for fid,fr in sorted(frames.items(),key=lambda x:int(x[0])):
            try:
                uri=fr['frame_properties']['streams'][CAM]['uri']
                name=member(info,seq,uri);assert name not in seen;seen.add(name)
                raw=z.read(name);im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                if im is None:raise ValueError('image decode')
                h,w=im.shape[:2];assert (w,h)==(4112,2504),('unexpected source dimensions',w,h)
                gt,crowd=parse_gt(doc,fr,w,h)
                # Crowd boxes cannot be scored as individual persons. Exclude
                # only by GT policy, identical for all detectors.
                if crowd:audit['crowd_excluded']+=1;continue
                records.append((im,gt));audit['completed']=len(records)
            except Exception as e:audit['errors'].append(dict(frame=fid,error=type(e).__name__+': '+str(e)[:200]))
    return records

def main(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    args.scratch.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);cv2.setNumThreads(2);start=time.monotonic()
    seq=args.sequence;url=BASE+seq+'.zip';p=args.scratch/(seq+'.zip')
    audit=dict(sequence=seq,url=url,doi='10.57806/9mv146r0',license='CC BY-SA 3.0 DE sensor data; CC0 annotations',status='NOT_STARTED',errors=[],completed=0)
    try:
        # This allowlist is fixed from the development manifest before data fetch.
        assert seq in SEQUENCES
        download(url,p,audit);records=load(p,seq,audit)
        if not records:raise RuntimeError('no eligible scored frames')
        det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json')
        policy=det.spec['policy']['0.01'];assert policy['thresholds']['shared_head']==[.25,.8]
        large=YOLO('yolov8s.pt').model.float().eval()
        assert hashlib.sha256(Path('yolov8s.pt').read_bytes()).hexdigest()==LARGE_SHA
        counts=defaultdict(Counter);rows=[];curves={};seconds=0.
        for k in range(0,len(records),4):
            batch=records[k:k+4];t=time.monotonic()
            ps=baseline_predictions(det,large,[im for im,gt in batch]);seconds+=time.monotonic()-t
            for j,(im,gt) in enumerate(batch):
                q={m:a[j] for m,a in ps.items()};methods=fixed_methods(q,policy)
                n=len(gt);i=len(rows);bt,bf=direct_counts(gt,methods['raw'])
                rows.append(dict(scene=seq,role='test',gt=n,base_tp=int(bt),base_fp=int(bf)))
                for m,c in score_curves(gt,q,seq).items():curves[i,m]=c
                for m,v in methods.items():
                    tp,fp=map(int,direct_counts(gt,v))
                    counts[seq,m].update(dict(tp=tp,fp=fp,fn=n-tp,gt=n,frames=1))
        s=summary(counts,rows,curves);audit['status']='COMPLETE';audit['inference_seconds_all_methods']=seconds
        s.update(audit=audit,policy=policy,scope='OSDaR23 development-only transfer of frozen MRSI model; 10-frame subsequences, not original held-out test or independent confirmation of previously researched scenes')
        (out/'summary.json').write_text(json.dumps(s,indent=2));print('OSDAR_TRANSFER_SUMMARY',json.dumps(s),flush=True)
    except Exception as e:
        audit['status']='BLOCKED';audit['error']=type(e).__name__+': '+str(e)[:400]
    finally:
        audit['seconds']=time.monotonic()-start
        (out/'audit.json').write_text(json.dumps(audit,indent=2));print('OSDAR_TRANSFER_AUDIT',json.dumps(audit),flush=True);p.unlink(missing_ok=True)
    if audit['status']!='COMPLETE':raise SystemExit(2)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sequence',choices=SEQUENCES,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);main(p.parse_args())
