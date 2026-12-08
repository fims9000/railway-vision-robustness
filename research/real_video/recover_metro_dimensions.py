"""Recover MRSI 20201112 only if actual annotation-image provenance is verifiable.
No blind GT scaling, no threshold fitting, no image exports.
"""
import argparse,base64,json,time,zipfile,hashlib
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_remaining_groups import inventory,select_windows,baseline_predictions,fixed_methods,score_curves,summary,LARGE_SHA
from run_frozen_external import get_record,decode
from run_bounded_mrsi import parse_metro
from run_tone_mrsi import RespectfulZip
from run_uav_verified import provenance
from run_dual_head import direct_counts
from dual_infer import Detector
from audit_mrsi import RECORD
GROUP='20201112'

def embedded_image(obj):
    s=obj.get('imageData')
    if not isinstance(s,str) or not s.strip():return None
    if s.startswith('data:'):s=s.split(',',1)[1]
    raw=base64.b64decode(s,validate=True)
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError('embedded image decode')
    return im

def resolve_annotation(raw,actual,imname):
    obj=json.loads(raw);gt,n,size,st=parse_metro(raw)
    a_size=(actual.shape[1],actual.shape[0])
    meta=dict(declared=list(size),archive=list(a_size),image_path=PurePosixPath(str(obj.get('imagePath','')).replace('\\','/')).name,has_embedded=bool(obj.get('imageData')),classes=dict(n),shape_types=dict(st))
    if (gt[:,6]<=0).any():return None,gt,meta,'ambiguous_person'
    if a_size==size:return actual,gt,meta,'direct_dimensions'
    embedded=embedded_image(obj)
    if embedded is None:return None,gt,meta,'no_embedded_image'
    meta['embedded']=[embedded.shape[1],embedded.shape[0]]
    if tuple(meta['embedded'])!=size:return None,gt,meta,'embedded_dimensions_invalid'
    # Actual source image used in LabelMe must match the paired official archive
    # image in complete-frame appearance and orientation, not a local crop.
    q=provenance(embedded,actual);meta['provenance']=q
    if not q['pass_check']:return None,gt,meta,'image_correspondence_unverified'
    # Evaluate the embedded annotated image exactly; no transformation of GT.
    return embedded,gt,meta,'verified_embedded'

def main(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);cv2.setNumThreads(2);start=time.monotonic()
    det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json')
    policy=det.spec['policy']['0.01'];assert policy['thresholds']['shared_head']==[.25,.8]
    large=YOLO('yolov8s.pt').model.float().eval()
    assert hashlib.sha256(Path('yolov8s.pt').read_bytes()).hexdigest()==LARGE_SHA
    rec=get_record(RECORD);file=next(f for f in rec['files'] if f['key']=='Metro.zip')
    f=RespectfulZip(file['links'].get('content') or file['links']['self'])
    audit=dict(source=RECORD,group=GROUP,checksum=file.get('checksum'),observations=[],errors=[],status_counts={})
    counts=defaultdict(Counter);rows=[];curves={};statuses=Counter()
    with zipfile.ZipFile(f) as z:
        groups,info,_=inventory(z,'M')
        sel=select_windows(groups[GROUP]);audit['selected']=len(sel);audit['eligible']=len(groups[GROUP])
        for start_i in range(0,len(sel),6):
            batch=sel[start_i:start_i+6];usable=[]
            try:f.prefetch(z,[info[p] for p,im in batch]+[info[im] for p,im in batch])
            except Exception as e:audit['errors'].append(dict(stage='prefetch',error=str(e)[:160]))
            for p,im in batch:
                try:
                    raw=z.read(p);image=decode(z,im)
                    a,gt,meta,status=resolve_annotation(raw,image,im)
                    statuses[status]+=1
                    audit['observations'].append(dict(status=status,**meta))
                    if a is not None:usable.append((a,gt))
                except Exception as e:
                    statuses['error']+=1;audit['errors'].append(dict(stage='read',error=type(e).__name__+': '+str(e)[:160]))
            if usable:
                ps=baseline_predictions(det,large,[a for a,gt in usable])
                for j,(im,gt) in enumerate(usable):
                    p={m:a[j] for m,a in ps.items()};methods=fixed_methods(p,policy)
                    n=len(gt);i=len(rows);bt,bf=direct_counts(gt,methods['raw']);g='M:'+GROUP
                    rows.append(dict(scene=g,role='test',gt=n,base_tp=int(bt),base_fp=int(bf)))
                    for m,c in score_curves(gt,p,g).items():curves[i,m]=c
                    for m,v in methods.items():
                        tp,fp=map(int,direct_counts(gt,v));counts[g,m].update(dict(tp=tp,fp=fp,fn=n-tp,gt=n,frames=1))
            audit['status_counts']=dict(statuses);audit['range_bytes']=f.received
            (out/'audit.json').write_text(json.dumps(audit,indent=2))
            print('RECOVERY_PROGRESS',min(start_i+6,len(sel)),len(rows),json.dumps(dict(statuses)),flush=True)
    print('RECOVERY_AUDIT',json.dumps({k:v for k,v in audit.items() if k!='observations'}),flush=True)
    if rows:
        s=summary(counts,rows,curves);s.update(audit=audit,policy=policy,seconds=time.monotonic()-start,scope='strictly verified embedded LabelMe images, no GT resizing, same selected sample and frozen model')
    else:
        s=dict(status='ANNOTATION_PROVENANCE_BLOCKED',frames=0,audit=audit,seconds=time.monotonic()-start)
    (out/'summary.json').write_text(json.dumps(s,indent=2))
    print('RECOVERY_SUMMARY',json.dumps({k:v for k,v in s.items() if k!='audit'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
