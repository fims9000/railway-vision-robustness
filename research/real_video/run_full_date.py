"""Expand the exact frozen policy to every annotated frame of the new Metro
date (not a new independent date). Inspect source-prefix consistency.
All failures are recorded; no sample replacement, no tuning.
"""
import argparse,json,re,time,zipfile
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_frozen_external import get_record,decode,eval_records
from run_tone_mrsi import RespectfulZip
from run_bounded_mrsi import parse_metro
from audit_mrsi import RECORD
from dual_infer import Detector

DATE='20210313'
def load(out):
    rec=get_record(RECORD);file=next(f for f in rec['files'] if f['key']=='Metro.zip')
    f=RespectfulZip(file['links'].get('content') or file['links']['self'])
    audit=dict(source=RECORD,date=DATE,errors=[],groups={})
    records=[]
    with zipfile.ZipFile(f) as z:
        info={x.filename:x for x in z.infolist() if not x.is_dir()}
        groups=defaultdict(list)
        for p in sorted(info):
            if '/Dataset_i/Visible/Obstacle/' not in p or '/label/' not in p or not p.endswith('.json'):continue
            m=re.fullmatch(r'('+DATE+r'.*)_([0-9]+)',PurePosixPath(p).stem)
            if not m:continue
            im=p.replace('/label/','/image/')[:-5]+'.png'
            if im in info:groups[str(PurePosixPath(im).parent)+'/'+m.group(1)].append((p,im,int(m.group(2))))
        audit['eligible']=sum(map(len,groups.values()))
        for group,rr in sorted(groups.items()):
            # Exact source prefix, not independent capture-date claim.
            before=len(records);rr.sort(key=lambda x:x[2])
            for start in range(0,len(rr),12):
                batch=rr[start:start+12]
                try:f.prefetch(z,[info[p] for p,i,n in batch])
                except Exception as e:audit['errors'].append(dict(group=group,stage='label_prefetch',error=str(e)[:150]))
                usable=[]
                for p,im,n in batch:
                    try:
                        gt,c,size,_=parse_metro(z.read(p))
                        if (gt[:,6]<=0).any():raise ValueError('ambiguous person')
                        usable.append((im,gt,size,n))
                    except Exception as e:audit['errors'].append(dict(group=group,index=n,stage='label',error=str(e)[:150]))
                try:f.prefetch(z,[info[im] for im,g,s,n in usable])
                except Exception as e:audit['errors'].append(dict(group=group,stage='image_prefetch',error=str(e)[:150]))
                for im,gt,size,n in usable:
                    try:
                        image=decode(z,im)
                        if (image.shape[1],image.shape[0])!=size:raise ValueError('image label dimensions')
                        records.append(dict(im=image,gt=gt,group=group,source='metro_full_date'))
                    except Exception as e:audit['errors'].append(dict(group=group,index=n,stage='image',error=str(e)[:150]))
                print('DATE_ACQUIRE',len(records),'of',audit['eligible'],flush=True)
            audit['groups'][group]=dict(eligible=len(rr),completed=len(records)-before)
        audit['range_bytes']=f.received
    (out/'inventory.json').write_text(json.dumps(audit,indent=2));print('DATE_AUDIT',json.dumps(audit),flush=True)
    return records
def main(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);cv2.setNumThreads(2)
    det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json')
    assert det.spec['policy']['0.01']['thresholds']['shared_head']==[.25,.8]
    large=YOLO('yolov8s.pt').model.float().eval()
    records=load(out);assert records
    s=eval_records(records,det,large,out,'metro_full_date')
    # The source-date level acceptance gate was NOT passed earlier. This
    # expansion is a within-date consistency analysis, never re-label it pass.
    s['independent_date_acceptance']=False
    (out/'summary.json').write_text(json.dumps(s,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
