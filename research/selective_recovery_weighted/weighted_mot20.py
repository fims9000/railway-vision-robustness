"""Controlled fragmentation of actual MOT20 example tracks, not GT-derived inputs."""
import argparse,sys,time,tempfile,zipfile,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'selective_recovery_external'))
from mot20_external import find_data,load_predictions,train,write,metrics_row,edge_candidates,score,global_links,add_boxes,pred_rows,save,solve
from benchmark import iou
from trackers.eval import evaluate_mot_sequence
from weighted import solve_weighted
SEEDS=(11,23)
BETAS=(.05,.2)
WINDOW=120
SCENE_SOURCE='MPNTrack'

def corrupt(a,condition,seed):
    rng=np.random.default_rng(seed);fs=[]
    lo,hi,g0,g1=(12,24,1,3) if condition=='light' else (7,14,3,6)
    for ident in sorted(set(a[:,1])):
        x=a[a[:,1]==ident];x=x[np.argsort(x[:,0])]
        for segment in np.split(x,np.where(np.diff(x[:,0])!=1)[0]+1):
            k=0
            while k<len(segment):
                size=int(rng.integers(lo,hi+1));v=segment[k:k+size]
                if len(v):fs.append(v[:,[0,2,3,4,5]].copy())
                k+=size+int(rng.integers(g0,g1+1))
    fs=[fs[k] for k in rng.permutation(len(fs))]
    return fs

def fragment_labels(gt,fs):
    # Evaluation-only labels: one-to-one localization matching to scored people.
    p=pred_rows(fs)[0];g=gt[(gt[:,6]>0)&(gt[:,7]==1)]
    byframe=defaultdict(list);gp=defaultdict(list)
    for row in p:byframe[int(row[0])].append(row)
    for row in g:gp[int(row[0])].append(row)
    counts=[Counter() for _ in fs]
    for t,rr in byframe.items():
        gg=np.asarray(gp[t]);rr=np.asarray(rr)
        if not len(gg):continue
        sim=iou(gg[:,2:6],rr[:,2:6]);ok=sim>=.5
        a,b=linear_sum_assignment(-ok.astype(float)*(1000+sim))
        for i,j in zip(a,b):
            if ok[i,j]:counts[int(rr[j,1])-1][int(gg[i,1])]+=1
    return counts

def pair_counts(ids,counts,lengths):
    group=defaultdict(list)
    for k,v in enumerate(ids):group[v].append(k)
    correct=wrong=unknown=0
    for nodes in group.values():
        for i,k in enumerate(nodes):
            c=counts[k];n=sum(c.values())
            for j in nodes[i+1:]:
                d=counts[j];m=sum(d.values());same=sum(v*d.get(g,0) for g,v in c.items())
                correct+=same;wrong+=n*m-same;unknown+=lengths[k]*lengths[j]-n*m
    return correct,wrong,unknown

def main(rail,archive,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);lm,bm=train(rail)
    rows=[];diag=[]
    with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory() as td:
        tmp=Path(td);seqs,gt,trackers=find_data(z)
        assert SCENE_SOURCE in trackers,sorted(trackers)
        for s in seqs:
            source=tmp/'source.txt';source.write_bytes(z.read(trackers[SCENE_SOURCE][s]));a=load_predictions(source);a=a[a[:,0]<=WINDOW]
            source.write_bytes(z.read(gt[s]));g=np.loadtxt(source,delimiter=',',ndmin=2);g=g[g[:,0]<=WINDOW]
            gp=tmp/(s+'.txt');np.savetxt(gp,g,delimiter=',',fmt='%.6f')
            for condition in ['light','heavy']:
                for seed in SEEDS:
                    fs=corrupt(a,condition,seed);assert fs
                    es=edge_candidates(fs);score(es,lm,bm);n=sum(map(len,fs));counts=fragment_labels(g,fs);lengths=list(map(len,fs))
                    def rec(method,op,l,f,metadata=None):
                        p,ids=pred_rows(fs,l,f);assert len(p)==n+len(f)
                        write(tmp/'pred.txt',p)
                        r=evaluate_mot_sequence(gp,tmp/'pred.txt',metrics=['CLEAR','HOTA','Identity'],class_config='mot20')
                        good,bad,unknown=pair_counts(ids,counts,lengths)
                        row=metrics_row(method,SCENE_SOURCE,r);row.update(sequence=s,condition=condition,seed=seed,operating=op,fragment_count=len(fs),input_boxes=n,links=len(l),fills=len(f),correct_observation_pairs=good,wrong_observation_pairs=bad,unmatched_observation_pairs=unknown)
                        rows.append(row)
                        if metadata is not None:diag.append(dict(sequence=s,condition=condition,seed=seed,method=method,operating=op,status=metadata.get('status'),pool=metadata.get('pool'),mipgap=metadata.get('mipgap'),idrisk=metadata.get('idrisk'),fprisk=metadata.get('fprisk'),max_selected_nodes=metadata.get('max_selected_nodes','not_recorded')))
                    rec('fragment_raw',0.,[],[])
                    for th in [.55,.65,.8]:
                        l=global_links(len(fs),es,th);f,_=add_boxes(fs,l,0.);rec('global_linear',th,l,f)
                    for beta in BETAS:
                        for name,group in [('local',False),('group',True)]:
                            l,f,m=solve(es,len(fs),beta*len(fs),beta*n,group);rec(name,beta,l,f,m)
                            l,f,m=solve_weighted(es,fs,beta,group);rec('weighted_'+name,beta,l,f,m)
                    print('completed',s,condition,seed,'fragments',len(fs),flush=True)
    save(out/'per_trial.csv',rows);save(out/'solver.csv',diag)
    ag=[]
    for condition in ['all','light','heavy']:
        for method,op in sorted(set((r['method'],r['operating']) for r in rows)):
            v=[r for r in rows if r['method']==method and r['operating']==op and (condition=='all' or r['condition']==condition)]
            sums={k:sum(r[k] for r in v) for k in ['TP','FP','FN','IDSW','IDTP','IDFP','IDFN','correct_observation_pairs','wrong_observation_pairs','unmatched_observation_pairs','links','fills']}
            means={k:float(np.mean([r[k] for r in v])) for k in ['HOTA','AssA','DetA']}
            ag.append(dict(condition=condition,method=method,operating=op,trials=len(v),**sums,**means,IDF1=2*sums['IDTP']/max(1,2*sums['IDTP']+sums['IDFP']+sums['IDFN'])))
    save(out/'aggregate.csv',ag)
    summary=dict(scope='real tracker outputs with controlled additional fragmentation/deletions; no GT-derived tracks; first 120 frames per sequence; no claim about full benchmark',source_tracker=SCENE_SOURCE,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),seeds=SEEDS,betas=BETAS,rows=len(rows),seconds=round(time.monotonic()-start,2),aggregate_all=[r for r in ag if r['condition']=='all'],solver_status=dict(Counter(str(r['status']) for r in diag)))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rail-root',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.rail_root,a.archive,a.output)
