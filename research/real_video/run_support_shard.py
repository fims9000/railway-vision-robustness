"""One group per bounded job. Save only aggregate evidence and hashed frame IDs."""
import argparse,hashlib,json,time,zipfile
from pathlib import Path
from email.utils import parsedate_to_datetime
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_frozen_external import get_record,decode
from run_mrsi import CachedZip,read_label,MAX_BYTES
from run_remaining_groups import inventory,select_windows,baseline_predictions,fixed_methods,LARGE_SHA
from recover_metro_dimensions import resolve_annotation
from run_dual_head import direct_counts
from dual_infer import Detector,prepare as input_tensor
from dual_head import shared_forward,unpack
from cross_support import MODES,GRID,prepare,gate
from audit_mrsi import RECORD
from support_shards import TUNE,TEST,CONTROLS,digest,atomic,load_best,add_frame,exclude,complete,choose_shards,calibrate,summarize

class DeadlineZip(CachedZip):
    def __init__(self,url,deadline):
        self.deadline=deadline
        super().__init__(url)
    def remaining(self):
        t=self.deadline-time.monotonic()
        if t<5:raise TimeoutError('group acquisition deadline')
        return t
    def fetch(self,start,end):
        for a,b,v in reversed(self.blocks):
            if a<=start and end<=b:return v[start-a:end-a]
        n=end-start
        assert 0<=start<end<=self.size
        if self.received+n>MAX_BYTES:raise RuntimeError('bounded transfer exceeded')
        for attempt in range(2):
            t=self.remaining()
            with self.session.get(self.url,headers={'Range':f'bytes={start}-{end-1}'},stream=True,timeout=(min(20,t),min(60,t))) as r:
                if r.status_code in (429,503):
                    header=r.headers.get('Retry-After','60')
                    try:delay=max(1,float(header))
                    except ValueError:
                        try:delay=max(1,parsedate_to_datetime(header).timestamp()-time.time())
                        except Exception:delay=60
                    if attempt or self.remaining()<=delay+5:raise RuntimeError('HTTP '+str(r.status_code)+'; retry deferred; Retry-After='+header)
                else:
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{self.size}':raise RuntimeError('range HTTP '+str(r.status_code))
                    a=r.raw.read(n+1)
                    if len(a)!=n:raise RuntimeError('short range')
                    self.received+=n;self.blocks.append((start,end,a));return a
            time.sleep(delay)
        raise RuntimeError('range unavailable')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def score_grid(gt,p):
    result={}
    for mode in MODES:
        q=prepare(p['raw'],p['head'],mode)
        result[mode]=np.array([[direct_counts(gt,gate(q,a,b)) for b in GRID] for a in GRID],dtype=int)
    return result
def predict_tune(det,ims):
    X,m=input_tensor(ims,det.size);a,b=shared_forward(det.base,det.adapted,X)
    return dict(raw=unpack(a,m,det.size),head=unpack(b,m,det.size))

def run(args):
    torch.set_num_threads(2);cv2.setNumThreads(2);start=time.monotonic()
    out=args.output;out.mkdir(parents=True,exist_ok=True);pout=out/'checkpoint.json'
    role='tune' if args.group in TUNE else 'test'
    assert args.group in TUNE+TEST
    cal=json.loads(args.calibration.read_text()) if args.calibration else None
    assert (role=='tune')==(cal is None)
    model_sha=sha(args.artifact/'specialist_head.pt');policy_sha=sha(args.artifact/'policy.json')
    if cal:assert cal['model_sha']==model_sha and cal['source_policy_sha']==policy_sha
    det=Detector(args.weights,args.artifact/'specialist_head.pt',args.artifact/'policy.json')
    policy=det.spec['policy']['0.01'];assert policy['thresholds']['shared_head']==[.25,.8]
    large=None
    if role=='test':
        large=YOLO('yolov8s.pt').model.float().eval()
        assert sha('yolov8s.pt')==LARGE_SHA
    d,g=args.group.split(':');name='Freight Rail.zip' if d=='F' else 'Metro.zip'
    file=next(f for f in get_record(RECORD)['files'] if f['key']==name)
    ident=dict(group=args.group,role=role,model_sha=model_sha,source_policy_sha=policy_sha,archive=file['checksum'],calibration_sha=digest(cal) if cal else None,protocol='support-shards-v1')
    f=DeadlineZip(file['links'].get('content') or file['links']['self'],start+args.seconds)
    with zipfile.ZipFile(f) as z:
        gg,info,_=inventory(z,d);chosen=select_windows(gg[g],18)
        ids=[digest([p,i]) for p,i in chosen];records=list(zip(ids,chosen))
        paths=list(args.resume.glob('**/checkpoint.json')) if args.resume and args.resume.exists() else []
        if pout.exists():paths.append(pout)
        x=load_best(paths,ident,ids);atomic(pout,x)
        if complete(x):atomic(pout,x);print('SHARD_COMPLETE',args.group,x['frames'],flush=True);return
        try:
            pending=[(id,p,i) for id,(p,i) in records if id not in x['done']]
            for k in range(0,len(pending),4):
                f.remaining();batch=pending[k:k+4]
                # Fail the entire unfinished batch on transport errors, rather
                # than retry individual reads repeatedly after rate limiting.
                f.prefetch(z,[info[p] for id,p,i in batch]+[info[i] for id,p,i in batch])
                ready=[]
                for id,p,i in batch:
                    raw=z.read(p);a=decode(z,i)
                    if d=='F':
                        gt,_,size=read_label(raw)
                        if (gt[:,6]<=0).any():exclude(x,id,'ambiguous_person');continue
                        if (a.shape[1],a.shape[0])!=size:exclude(x,id,'dimension_mismatch');continue
                    else:
                        a,gt,_,status=resolve_annotation(raw,a,i)
                        if a is None:exclude(x,id,status);continue
                    ready.append((id,a,gt))
                if ready:
                    ims=[a for id,a,gt in ready]
                    ps=predict_tune(det,ims) if role=='tune' else baseline_predictions(det,large,ims)
                    for j,(id,a,gt) in enumerate(ready):
                        q={m:v[j] for m,v in ps.items()}
                        if role=='tune':
                            add_frame(x,id,len(gt),{'raw':direct_counts(gt,q['raw'][q['raw'][:,4]>=.25])},score_grid(gt,q))
                        else:
                            fixed=fixed_methods(q,policy)
                            pp={m:fixed[m] for m in CONTROLS}
                            for m in MODES:pp['support_'+m]=gate(prepare(q['raw'],q['head'],m),*cal['modes'][m]['thresholds'])
                            pp['selected']=pp['support_'+cal['selected']]
                            add_frame(x,id,len(gt),{m:direct_counts(gt,v) for m,v in pp.items()})
                x['range_bytes_this_attempt']=f.received;atomic(pout,x)
                print('SHARD_PROGRESS',args.group,len(x['done']),len(ids),x['frames'],flush=True)
            assert complete(x),'no scored frames or incomplete group'
        except Exception as e:
            x['errors'].append(dict(type=type(e).__name__,message=str(e)[:300]))
            atomic(pout,x);raise
        atomic(pout,x);print('SHARD_COMPLETE',args.group,x['frames'],x['gt'],flush=True)
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('group');a.add_argument('--group',choices=TUNE+TEST,required=True);a.add_argument('--weights',type=Path,required=True);a.add_argument('--artifact',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--calibration',type=Path);a.add_argument('--resume',type=Path);a.add_argument('--seconds',type=int,default=2000)
    for name in ('calibrate','summarize'):
        b=sub.add_parser(name);b.add_argument('--shards',type=Path,required=True);b.add_argument('--output',type=Path,required=True)
        if name=='summarize':b.add_argument('--calibration',type=Path,required=True)
    a=p.parse_args()
    if a.command=='group':run(a)
    elif a.command=='calibrate':
        cal=calibrate(choose_shards(a.shards.glob('**/checkpoint.json'),TUNE,'tune'));atomic(a.output,cal);print('SHARD_CALIBRATION',json.dumps(cal),flush=True)
    else:
        cal=json.loads(a.calibration.read_text());s=summarize(choose_shards(a.shards.glob('**/checkpoint.json'),TEST,'test',digest(cal)),cal);atomic(a.output,s);print('SHARD_SUMMARY',json.dumps(s),flush=True)
if __name__=='__main__':main()
