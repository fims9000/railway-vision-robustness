"""Post-hoc correction: preserve complete tracker identities, no fragmentation.
Exploratory follow-up on previously inspected MOT17 val; not a new independent test.
"""
import argparse,json,sys,tempfile,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'selective_recovery_real'))
from real_transfer import train,track,same_id_linear,write,metrics_row,ByteTrackTracker,OCSORTTracker,download_dataset,evaluate_mot_sequences
from benchmark import edge_candidates,score,add_boxes,pred_rows,save
from path_optimizer import solve


def split_with_ids(a):
 fs=[];parents=[]
 for i in sorted(set(a[:,1])):
  r=a[a[:,1]==i];r=r[np.argsort(r[:,0])];splits=np.where(np.diff(r[:,0])!=1)[0]+1
  for x in np.split(r,splits):
   if len(x):fs.append(x[:,[0,2,3,4,5]]);parents.append(int(i))
 return fs,parents


def identity_selective(a,lm,bm,threshold=.5):
 fs,parent=split_with_ids(a);es=edge_candidates(fs);es=[e for e in es if parent[e['i']]==parent[e['j']] and e['j']==e['i']+1];score(es,lm,bm);fills,_=add_boxes(fs,es,threshold)
 return np.vstack([a,np.asarray([[t,parent[i],*b] for i,t,b in fills]).reshape(-1,6)])


def whole_tracks(a):
 fs=[]
 for i in sorted(set(a[:,1])):
  r=a[a[:,1]==i];r=r[np.argsort(r[:,0])];fs.append(r[:,[0,2,3,4,5]])
 return fs


def main(rail,root,out):
 start=time.monotonic();out.mkdir(parents=True,exist_ok=True);lm,bm=train(rail)
 download_dataset(name='mot17',split='val',asset=['annotations','detections'],output=str(root));root=root/'mot17'/'val';seqs=sorted(p for p in root.glob('MOT17-*-FRCNN') if (p/'gt'/'gt.txt').is_file() and (p/'det'/'det.txt').is_file());assert len(seqs)==7
 rows=[];diag=[];methods=['original','same_id_linear','same_id_selective','preserve_local','preserve_group']
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp);seqmap=tmp/'seqmap.txt';seqmap.write_text('name\n'+'\n'.join(p.name for p in seqs)+'\n')
  for name,cls in [('ByteTrack',ByteTrackTracker),('OC-SORT',OCSORTTracker)]:
   for seq in seqs:
    a,_=track(seq,cls);b=identity_selective(a,lm,bm);fs=whole_tracks(b);es=edge_candidates(fs);score(es,lm,bm);n=sum(len(f) for f in fs);results={'original':a,'same_id_linear':same_id_linear(a),'same_id_selective':b}
    for key,g in [('preserve_local',False),('preserve_group',True)]:
     l,f,m=solve(es,len(fs),.2*len(fs),.2*n,g);results[key]=pred_rows(fs,l,f)[0];m.setdefault('objective',0.0);diag.append(dict(tracker=name,sequence=seq.name,method=key,**m))
    for key,v in results.items():write(tmp/name/key/(seq.name+'.txt'),v)
    print('tracked',name,seq.name,flush=True)
   for key in methods:
    r=evaluate_mot_sequences(gt_dir=root,tracker_dir=tmp/name/key,seqmap=seqmap,metrics=['CLEAR','HOTA','Identity'],class_config='mot17')
    for v in [*r.sequences.values(),r.aggregate]:rows.append(metrics_row(key,name,v))
    print('metric',json.dumps(rows[-1]),flush=True)
 save(out/'metrics.csv',rows);save(out/'solver.csv',diag);(out/'manifest.json').write_text(json.dumps(dict(scope='post-hoc exploratory identity-preserving correction on already inspected MOT17 val; not independent',training='RailEye DEV only; no MOT labels for tuning or inference',threshold=.5,beta=.2,methods=methods,seconds=round(time.monotonic()-start,2)),indent=2));print('DONE',len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--mot-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.mot_root,a.output)
