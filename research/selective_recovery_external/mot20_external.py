"""External, fixed-method validation on MOT20 example tracks from TrackEval.
No MOT20 ground truth is used to predict. No hyperparameter selection on MOT20.
"""
import argparse,json,sys,tempfile,time,zipfile,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'selective_recovery_preserve'))
from preserve_ids import train,identity_selective,whole_tracks,same_id_linear,write,metrics_row,evaluate_mot_sequences,edge_candidates,score,solve,pred_rows,save
from benchmark import chain_risk,global_links,add_boxes

def find_data(z):
    names=z.namelist()
    sequences=['MOT20-01','MOT20-02','MOT20-03','MOT20-05']
    gt={}
    candidates={}
    for name in names:
        parts=name.split('/')
        for s in sequences:
            if name.endswith('/'+s+'/gt/gt.txt') and 'MOT20-train' in parts and 'gt' in parts:
                gt[s]=name
            if name.endswith('/'+s+'.txt') and 'MOT20-train' in parts and 'trackers' in parts:
                k=parts.index('MOT20-train')
                if k+1<len(parts)-1:
                    candidates.setdefault(parts[k+1],{})[s]=name
    assert set(gt)==set(sequences), ('missing ground truth',gt)
    candidates={k:v for k,v in candidates.items() if set(v)==set(sequences)}
    assert candidates, ('no complete example tracks', names[:30])
    print('TRACKERS',sorted(candidates),flush=True)
    return sequences,gt,candidates

def load_predictions(p):
    a=np.loadtxt(p,delimiter=',',ndmin=2)
    a=a[:,:6]
    assert len(a)>0 and np.isfinite(a).all() and (a[:,0]>=1).all() and (a[:,1]>=0).all() and (a[:,4:6]>0).all()
    assert len(set(map(tuple,a[:,:2])))==len(a)
    return a

def assert_preserved(a,b):
    # All source observations must remain unchanged, and each original track
    # maps to a single output identity. Merging may relabel but cannot split.
    idx={}
    for r in b:idx.setdefault(tuple(r[[0,2,3,4,5]]),set()).add(int(r[1]))
    for ident in set(a[:,1]):
        choices=None
        for r in a[a[:,1]==ident]:
            ids=idx.get(tuple(r[[0,2,3,4,5]]),set())
            choices=ids if choices is None else choices&ids
            assert choices, ('missing or split original track',ident)
    assert len(set(map(tuple,b[:,:2])))==len(b)

def main(rail,archive,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    lm,bm=train(rail)
    rows=[];diag=[];meta=[]
    methods=['original','same_id_linear','same_id_selective','global_preserve','preserve_local','preserve_group']
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as td:
        tmp=Path(td);seqs,gt,trackers=find_data(z)
        seqmap=tmp/'seqmap.txt';seqmap.write_text('name\n'+'\n'.join(seqs)+'\n')
        for s in seqs:
            p=tmp/'gt'/s/'gt'/'gt.txt';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(gt[s]))
        for tracker,files in sorted(trackers.items()):
            for s in seqs:
                p=tmp/'source.txt';p.write_bytes(z.read(files[s]));a=load_predictions(p)
                b=identity_selective(a,lm,bm);fs=whole_tracks(b);es=edge_candidates(fs);score(es,lm,bm);n=sum(len(f) for f in fs)
                results={'original':a,'same_id_linear':same_id_linear(a),'same_id_selective':b}
                l=global_links(len(fs),es,.65);f,_=add_boxes(fs,l,.65);results['global_preserve']=pred_rows(fs,l,f)[0]
                for name,g in [('preserve_local',False),('preserve_group',True)]:
                    l,f,m=solve(es,len(fs),.2*len(fs),.2*n,g);results[name]=pred_rows(fs,l,f)[0]
                    diag.append(dict(tracker=tracker,sequence=s,method=name,status=m['status'],pool=m['pool'],boxvars=m['boxvars'],idrisk=m['idrisk'],fprisk=m['fprisk'],mipgap=m['mipgap'],merges=len(l),fills=len(f)))
                for name,pred in results.items():
                    assert_preserved(a,pred)
                    write(tmp/'pred'/tracker/name/(s+'.txt'),pred)
                meta.append(dict(tracker=tracker,sequence=s,observations=len(a),tracks=len(fs),candidate_edges=len(es)))
                print('prepared',tracker,s,len(a),len(fs),len(es),flush=True)
            for name in methods:
                r=evaluate_mot_sequences(gt_dir=tmp/'gt',tracker_dir=tmp/'pred'/tracker/name,seqmap=seqmap,metrics=['CLEAR','HOTA','Identity'],class_config='mot20')
                for v in [*r.sequences.values(),r.aggregate]:rows.append(metrics_row(name,tracker,v))
                print('metric',json.dumps(rows[-1]),flush=True)
    save(out/'metrics.csv',rows);save(out/'solver.csv',diag);save(out/'metadata.csv',meta)
    (out/'manifest.json').write_text(json.dumps(dict(scope='external MOT20 train labels used only in evaluation; actual published TrackEval example tracks; identity-preserving correction fixed after exploratory MOT17',archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),methods=methods,trackers=sorted(trackers),sequences=seqs,train_stations=['00','02','06'],seconds=round(time.monotonic()-start,2)),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.archive,a.output)
