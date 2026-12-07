"""Evaluate only original UAV-RSOD images whose annotation image is
verified to be a full-frame resize/re-encoding of that original.
No synthetic/rotated/flipped/cropped image used for detector inference.
"""
import argparse,json,time,zipfile,hashlib,os
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import cv2,numpy as np,requests,torch
from skimage.metrics import structural_similarity
from ultralytics import YOLO
from run_frozen_external import get_record,UAV,eval_records
from run_mrsi import read_label
from dual_infer import Detector

# These are image-provenance checks, not model parameters.
# Require very high full-frame structural similarity and unique match.
MIN_SSIM=.985
MAX_MAE=.025
MARGIN=.01
MIN_EDGE_CORR=.98
MAX_BYTES=1_000_000_000

def download(file,path):
    expected=int(file['size']);assert expected<=MAX_BYTES
    url=file['links'].get('content') or file['links']['self']
    md5=hashlib.md5();received=0;start=time.monotonic()
    with requests.get(url,stream=True,timeout=(30,60)) as r:
        r.raise_for_status()
        with path.open('wb') as f:
            for chunk in r.iter_content(2**20):
                if not chunk:continue
                received+=len(chunk)
                if received>expected or time.monotonic()-start>720:raise RuntimeError('download limit')
                md5.update(chunk);f.write(chunk)
    assert received==expected and 'md5:'+md5.hexdigest()==file['checksum']
    print('UAV_DOWNLOAD',file['key'],received,flush=True)

def read_image(z,p):
    im=cv2.imdecode(np.frombuffer(z.read(p),np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError('bad image')
    return im

def thumb(im,size):
    return cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA).astype(np.float32)/255.

def provenance(a,b):
    # Compare complete original/annotation image in the same orientation.
    # Square thumbnails remove only resize/aspect-ratio effects; no local
    # alignment or feature-based warping is allowed.
    x=thumb(a,192);y=thumb(b,192)
    mae=float(np.abs(x-y).mean())
    s=float(structural_similarity(x,y,channel_axis=2,data_range=1.))
    def gradient(im):
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        return np.concatenate([cv2.Sobel(gray,cv2.CV_32F,dx,dy).ravel() for dx,dy in ((1,0),(0,1))])
    gx,gy=gradient(x),gradient(y)
    den=np.linalg.norm(gx)*np.linalg.norm(gy);corr=float(gx@gy/den) if den>1e-8 else 0.
    return dict(mae=mae,ssim=s,edge_corr=corr,pass_check=mae<=MAX_MAE and s>=MIN_SSIM and corr>=MIN_EDGE_CORR)

def collect(z,w,out):
    orig=[a for a in z.infolist() if not a.is_dir() and '/1 Images/' in a.filename and Path(a.filename).suffix.lower() in ('.jpg','.jpeg','.png','.bmp')]
    assert len(orig)==315,('original layout',len(orig))
    info={a.filename:a for a in w.infolist() if not a.is_dir()}
    pairs=[]
    for p in sorted(info):
        if Path(p).suffix.lower() not in ('.jpg','.jpeg','.png','.bmp'):continue
        l=str(PurePosixPath(p).with_suffix('.xml'))
        if l in info:pairs.append((p,l))
    assert pairs
    # Coarse descriptor shortlist, normalized whole-image color pixels.
    ds=np.stack([thumb(read_image(z,a.filename),24).ravel() for a in orig])
    best={};checks=Counter();classes=Counter();errors=[]
    for k,(p,l) in enumerate(pairs):
        try:
            b=read_image(w,p);v=thumb(b,24).ravel()
            dist=np.abs(ds-v).mean(axis=1);order=np.argsort(dist,kind='stable')
            if dist[order[1]]-dist[order[0]]<MARGIN:checks['ambiguous']+=1;continue
            j=int(order[0]);a=read_image(z,orig[j].filename)
            q=provenance(a,b)
            if not q['pass_check']:checks['provenance_failed']+=1;continue
            g,c,size=read_label(w.read(l));classes.update(c)
            if (b.shape[1],b.shape[0])!=size or (g[:,6]<=0).any():checks['invalid_label']+=1;continue
            # Map verified resized annotation to original image coordinates.
            g=g.copy();g[:,2:6]*=[a.shape[1]/b.shape[1],a.shape[0]/b.shape[0],a.shape[1]/b.shape[1],a.shape[0]/b.shape[0]]
            r=dict(path=orig[j].filename,gt=g,group='UAV-RSOD',source='uav_resize_verified',provenance=q)
            if j not in best or q['ssim']>best[j]['provenance']['ssim']:best[j]=r
            checks['eligible_pairs']+=1
        except Exception as e:errors.append(type(e).__name__+': '+str(e)[:150])
        if (k+1)%200==0:print('UAV_MATCH',k+1,len(pairs),len(best),flush=True)
    rows=[]
    for j,r in sorted(best.items()):
        r['im']=read_image(z,r['path']);rows.append(r)
    audit=dict(original_images=len(orig),annotated_pairs=len(pairs),verified_originals=len(rows),checks=dict(checks),class_counts=dict(classes),errors=errors[:50],error_count=len(errors),ssim_min=min((r['provenance']['ssim'] for r in rows),default=None),mae_max=max((r['provenance']['mae'] for r in rows),default=None),edge_corr_min=min((r['provenance']['edge_corr'] for r in rows),default=None),scored_persons=sum(len(r['gt']) for r in rows),criteria=dict(ssim=MIN_SSIM,mae=MAX_MAE,margin=MARGIN,edge_corr=MIN_EDGE_CORR),scope='verified same-orientation full-frame resized/re-encoded originals; no independent recording grouping, no raw export')
    (out/'inventory.json').write_text(json.dumps(audit,indent=2));print('UAV_RESIZE_AUDIT',json.dumps(audit),flush=True)
    return rows

def main(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True);args.scratch.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);cv2.setNumThreads(2)
    try:
        rec=get_record(UAV)
        paths=[]
        for prefix in ('V1 ','V2 '):
            file=next(f for f in rec['files'] if f['key'].startswith(prefix));path=args.scratch/(prefix.strip()+'.zip');download(file,path);paths.append(path)
        with zipfile.ZipFile(paths[0]) as z,zipfile.ZipFile(paths[1]) as w:rows=collect(z,w,out)
        if not rows or not sum(len(r['gt']) for r in rows):raise RuntimeError('no verified annotated person images')
        det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json');large=YOLO('yolov8s.pt').model.float().eval()
        assert det.spec['policy']['0.01']['thresholds']['shared_head']==[.25,.8]
        s=eval_records(rows,det,large,out,'uav_resize_verified')
        (out/'summary.json').write_text(json.dumps(s,indent=2))
    except Exception as e:
        msg=dict(status='FAILED_OR_NO_ELIGIBLE_DATA',error=type(e).__name__+': '+str(e)[:500])
        (out/'error.json').write_text(json.dumps(msg,indent=2));print('UAV_RESIZE_ERROR',json.dumps(msg),flush=True)
    finally:
        for p in args.scratch.glob('*.zip'):p.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);main(p.parse_args())
