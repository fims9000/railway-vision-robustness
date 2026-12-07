"""Frozen RailEye geometry model transfer to real public MOT17 detections.
Actual ByteTrack/OC-SORT, reference-style MOT metrics. No MOT labels in inference.
"""
import argparse,configparser,json,sys,tempfile,time
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'selective_recovery'))
from benchmark import SEEDS,CONDITIONS,load,simulate,edge_candidates,labels,fit,score,global_links,add_boxes,pred_rows,iou,save,MAX_GAP
from path_optimizer import solve
from trackers import ByteTrackTracker,OCSORTTracker,load_mot_file,download_dataset
from trackers.eval import evaluate_mot_sequences
import supervision as sv
DEV={'00','02','06'}


def train(rail):
 parts=[]
 for p in sorted((rail/'anno'/'mot').glob('*.gt')):
  if p.stem.split('-')[1] not in DEV:continue
  gt=load(p)
  for c in CONDITIONS:
   for seed in SEEDS:
    fs,ys,_=simulate(gt,c,seed);es=edge_candidates(fs);parts.append(labels(gt,fs,ys,es))
 assert len(parts)==4*3*len(SEEDS)
 x,y,bx,by=[sum((p[k] for p in parts),[]) for k in range(4)]
 return fit(x,y),fit(bx,by)


def track(seq,cls):
 det=load_mot_file(seq/'det'/'det.txt');length=max(det);fps=30
 if (seq/'seqinfo.ini').is_file():
  config=configparser.ConfigParser();config.read(seq/'seqinfo.ini');length=config.getint('Sequence','seqLength',fallback=length);fps=config.getint('Sequence','frameRate',fallback=30)
 # Default tracker parameters; actual public confidence, no per-sequence tuning.
 tracker=cls();rows=[];confmin=1e9;confmax=-1e9
 for t in range(1,length+1):
  d=det.get(t)
  if d is None:ds=sv.Detections.empty()
  else:
   valid=(d.boxes[:,2:]>0).all(axis=1)&np.isfinite(d.boxes).all(axis=1)&np.isfinite(d.confidences)
   boxes=d.boxes[valid].copy();boxes[:,2:]+=boxes[:,:2];conf=d.confidences[valid];confmin=min(confmin,float(np.min(conf,initial=1e9)));confmax=max(confmax,float(np.max(conf,initial=-1e9)))
   ds=sv.Detections(xyxy=boxes,confidence=conf,class_id=np.zeros(len(boxes),dtype=int))
  tracked=tracker.update(ds)
  if tracked.tracker_id is None:continue
  for ident,b in zip(tracked.tracker_id,tracked.xyxy):
   if ident>=0 and np.isfinite(b).all() and (b[2:]>b[:2]).all():rows.append([t,int(ident),b[0],b[1],b[2]-b[0],b[3]-b[1]])
 a=np.array(rows).reshape(-1,6);assert len(a)>0 and len(set(map(tuple,a[:,:2])))==len(a)
 return a,dict(sequence=seq.name,frames=length,fps=fps,det_rows=sum(len(d.boxes) for d in det.values()),conf_min=confmin,conf_max=confmax,base_rows=len(a),base_tracks=len(set(a[:,1])))


def fragments(a):
 fs=[]
 for i in sorted(set(a[:,1])):
  r=a[a[:,1]==i];r=r[np.argsort(r[:,0])];splits=np.where(np.diff(r[:,0])!=1)[0]+1
  fs.extend(x[:,[0,2,3,4,5]] for x in np.split(r,splits) if len(x))
 return fs


def same_id_linear(a):
 base=defaultdict(list)
 for r in a:base[int(r[0])].append(r[2:])
 out=[]
 for ident in sorted(set(a[:,1])):
  r=a[a[:,1]==ident];r=r[np.argsort(r[:,0])]
  for x,y in zip(r,r[1:]):
   dt=int(y[0]-x[0])
   if dt<=1 or dt>MAX_GAP:continue
   for t in range(int(x[0])+1,int(y[0])):
    alpha=(t-x[0])/dt;b=(1-alpha)*x[2:]+alpha*y[2:]
    if np.max(iou(b,base[t]),initial=0)>=.5:continue
    base[t].append(b);out.append([t,ident,*b])
 return np.vstack([a,np.asarray(out).reshape(-1,6)])


def write(p,a):
 p.parent.mkdir(parents=True,exist_ok=True);a=a[np.lexsort((a[:,1],a[:,0]))];assert len(set(map(tuple,a[:,:2])))==len(a)
 np.savetxt(p,np.c_[a,np.ones(len(a)),-np.ones((len(a),3))],delimiter=',',fmt=['%d','%d','%.5f','%.5f','%.5f','%.5f','%.3f','%d','%d','%d'])


def metrics_row(name,tracker,r):
 return dict(tracker=tracker,method=name,sequence=r.sequence,TP=r.CLEAR.CLR_TP,FP=r.CLEAR.CLR_FP,FN=r.CLEAR.CLR_FN,IDSW=r.CLEAR.IDSW,MOTA=r.CLEAR.MOTA,HOTA=r.HOTA.HOTA,DetA=r.HOTA.DetA,AssA=r.HOTA.AssA,IDF1=r.Identity.IDF1,IDTP=r.Identity.IDTP,IDFP=r.Identity.IDFP,IDFN=r.Identity.IDFN)


def main(rail,root,out):
 start=time.monotonic();out.mkdir(parents=True,exist_ok=True);lm,bm=train(rail)
 download_dataset(name='mot17',split='val',asset=['annotations','detections'],output=str(root))
 root=root/'mot17'/'val';seqs=sorted(p for p in root.glob('MOT17-*-FRCNN') if (p/'gt'/'gt.txt').is_file() and (p/'det'/'det.txt').is_file());assert len(seqs)==7,[p.name for p in seqs]
 rows=[];diag=[];meta=[];methods=['original','same_id_linear','fragment_raw','global_linear','global_selective','path_local','path_group']
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp);seqmap=tmp/'seqmap.txt';seqmap.write_text('name\n'+'\n'.join(p.name for p in seqs)+'\n')
  for name,cls in [('ByteTrack',ByteTrackTracker),('OC-SORT',OCSORTTracker)]:
   for seq in seqs:
    a,md=track(seq,cls);fs=fragments(a);es=edge_candidates(fs);score(es,lm,bm);n=sum(len(f) for f in fs);md.update(tracker=name,fragments=len(fs),candidate_edges=len(es));meta.append(md)
    results={'original':a,'same_id_linear':same_id_linear(a),'fragment_raw':pred_rows(fs)[0]};l=global_links(len(fs),es,.65)
    for key,bt in [('global_linear',0.),('global_selective',.65)]:f,_=add_boxes(fs,l,bt);results[key]=pred_rows(fs,l,f)[0]
    for key,g in [('path_local',False),('path_group',True)]:l,f,m=solve(es,len(fs),.2*len(fs),.2*n,g);results[key]=pred_rows(fs,l,f)[0];diag.append(dict(tracker=name,sequence=seq.name,method=key,**m))
    for key,v in results.items():write(tmp/name/key/(seq.name+'.txt'),v)
    print('tracked',name,seq.name,'observations',len(a),flush=True)
   for key in methods:
    r=evaluate_mot_sequences(gt_dir=root,tracker_dir=tmp/name/key,seqmap=seqmap,metrics=['CLEAR','HOTA','Identity'],class_config='mot17')
    for v in [*r.sequences.values(),r.aggregate]:rows.append(metrics_row(key,name,v))
    print('metric',json.dumps(rows[-1]),flush=True)
 save(out/'metrics.csv',rows);save(out/'solver.csv',diag);save(out/'metadata.csv',meta);(out/'manifest.json').write_text(json.dumps(dict(scope='frozen cross-domain transfer, real public FRCNN detections, MOT17 validation split, not official test leaderboard',train_stations=sorted(DEV),tracker_package='trackers==2.7.1',methods=methods,sequence_names=[p.name for p in seqs],group_budget=.2,thresholds=dict(link=.65,box=.65),seconds=round(time.monotonic()-start,2)),indent=2));print('DONE',len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.mot_root,a.output)
