"""Train a specialist head and compare source-specific acceptance gates.
Same backbone, same data for every trained method; no test threshold fitting.
"""
import argparse,json,hashlib,time,re,zipfile
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import cv2,numpy as np,requests,torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from run_tone_mrsi import RespectfulZip,key,FIT,TUNE,TEST,make_input,train_model
from run_mrsi import select
from run_bounded_mrsi import parse_metro,pack
from run_motion import prefix,at,aggregate,pick,SHA
from audit_mrsi import RECORD
from phase import restore
from visual import iou
from dual_head import verify_backbone,shared_forward,single_forward,unpack,accept
SIZE=896
BATCH=4
GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.65,.8,.9,1.01)
BUDGETS=(0.,.01,.02)
SINGLE=['raw','head','larger','raw1280']
PAIR={'shared_head':'head','pretrained_ensemble':'larger','flip_ensemble':'flip'}
METHODS=SINGLE+list(PAIR)+['equal_head']
DOMAINS=('F','M')

def get_records_new(file):
    archive=file['key'];f=RespectfulZip(file['links'].get('content') or file['links']['self'])
    out=[];errors=[];classes=Counter();chosen=[]
    with zipfile.ZipFile(f) as z:
        if archive=='Freight Rail.zip':
            clips,audit,infos=select(z,f)
            for c in clips:
                for r in c['records']:
                    chosen.append(dict(path=r['path'],gt=r['gt'],size=r['size'],group='F:'+c['group'],role=c['role']))
        else:
            infos={x.filename:x for x in z.infolist() if not x.is_dir()}
            groups=defaultdict(list)
            for p in sorted(infos):
                if '/Dataset_i/Visible/Obstacle/' not in p or '/label/' not in p or not p.endswith('.json'):continue
                m=re.match(r'(20[0-9]{6})',PurePosixPath(p).stem)
                im=p.replace('/label/','/image/')[:-5]+'.png'
                if m and m.group(1) in FIT|TUNE|TEST and im in infos:groups[m.group(1)].append((p,im))
            for g in sorted(FIT|TUNE|TEST):
                # Fixed filename-hash sample; no inspection of detector results.
                ordered=sorted(groups[g],key=lambda x:key(x[0]))
                pool=ordered[16:48] if g in TEST else ordered[:16]
                try:f.prefetch(z,[infos[p] for p,im in pool])
                except Exception as e:errors.append(dict(group=g,stage='label_prefetch',error=str(e)[:200]))
                pos=[];neg=[]
                for p,im in pool:
                    try:
                        a,n,size,st=parse_metro(z.read(p));classes.update(n)
                        if (a[:,6]<=0).any():continue
                        r=dict(path=im,gt=a,size=size,group='M:'+g,role='fit' if g in FIT else 'tune' if g in TUNE else 'test')
                        (pos if len(a) else neg).append(r)
                    except Exception as e:errors.append(dict(group=g,stage='label',error=str(e)[:160]))
                pmax,nmax=(16,8) if g in TEST else (8,4)
                v=pos[:pmax]+neg[:nmax];left=pos[pmax:]+neg[nmax:]
                chosen+=v+left[:max(0,pmax+nmax-len(v))]
        # Skip any ambiguous-person training image to avoid treating ignored
        # persons as negative. The same rule is applied in all evaluation roles.
        chosen=[r for r in chosen if not (r['gt'][:,6]<=0).any()]
        for k in range(0,len(chosen),8):
            batch=chosen[k:k+8]
            try:f.prefetch(z,[infos[r['path']] for r in batch])
            except Exception as e:errors.append(dict(stage='image_prefetch',error=str(e)[:200]))
            for r in batch:
                try:
                    im=cv2.imdecode(np.frombuffer(z.read(r['path']),np.uint8),cv2.IMREAD_COLOR)
                    if im is None:raise ValueError('image decode failed')
                    if (im.shape[1],im.shape[0])!=r['size']:raise ValueError('image/label size mismatch')
                    out.append(dict(r,im=im))
                except Exception as e:errors.append(dict(group=r['group'],stage='image',error=str(e)[:200]))
            print('ACQUIRE',archive,len(out),'of',len(chosen),flush=True)
    stats=dict(archive=archive,selected=len(chosen),completed=len(out),errors=errors,classes=dict(classes),range_bytes=f.received,groups=sorted({r['group'] for r in out}),roles=dict(Counter(r['role'] for r in out)))
    return out,stats



def direct_counts(gt,p):
    g=gt[:,2:6];sim=iou(g,p[:,:4]);ok=sim>=.5
    i,j=linear_sum_assignment(-ok.astype(float)*(1000+sim))
    tp=sum(bool(ok[a,b]) for a,b in zip(i,j))
    return np.array([tp,len(p)-tp],dtype=int)

def collect(data,base,adapted,large):
    rows=[];times=Counter();checked=False
    for start in range(0,len(data),BATCH):
        batch=data[start:start+BATCH];X,M,meta,_=make_input(batch,SIZE)
        def timed(name,call):
            t=time.monotonic();y=call();times[name]+=time.monotonic()-t;return y
        a,b=timed('shared_forward',lambda:shared_forward(base,adapted,X))
        if not checked:
            raw=single_forward(base,X);head=single_forward(adapted,X)
            torch.testing.assert_close(a,raw,rtol=1e-5,atol=1e-5)
            torch.testing.assert_close(b,head,rtol=1e-5,atol=1e-5)
            checked=True
        raw,head=timed('shared_nms',lambda:(unpack(a,meta,SIZE),unpack(b,meta,SIZE)))
        # Timing of independent raw model measured separately, not estimated
        # from shared timing; all timings include the corresponding NMS.
        def single(model,Z,mm,size):
            return unpack(single_forward(model,Z),mm,size)
        direct=timed('raw',lambda:single(base,X,meta,SIZE))
        for p,q in zip(raw,direct):np.testing.assert_allclose(p,q,rtol=1e-5,atol=1e-5)
        larger=timed('larger',lambda:single(large,X,meta,SIZE))
        flip=timed('flip',lambda:unpack_flip(single_forward(base,X.flip(-1)),meta,SIZE))
        Xh,_,mh,_=make_input(batch,1280);high=timed('raw1280',lambda:single(base,Xh,mh,1280))
        for j,r in enumerate(batch):
            p=dict(raw=raw[j],head=head[j],larger=larger[j],flip=flip[j],raw1280=high[j])
            bt,bf=direct_counts(r['gt'],p['raw'][p['raw'][:,4]>=.25])
            rows.append(dict(scene=r['group'],role=r['role'],gt=r['gt'],base_tp=int(bt),base_fp=int(bf),p=p))
        print('DUAL_BATCH',len(rows),'of',len(data),flush=True)
    return rows,dict(times)

def unpack_flip(p,meta,size):
    from ultralytics.utils.nms import non_max_suppression
    rr=non_max_suppression(p.clone(),conf_thres=.01,iou_thres=.6,classes=[0],max_det=300,max_time_img=5.)
    out=[]
    for a,m in zip(rr,meta):
        a=a[:,:5].cpu().numpy().copy();a[:,2:4]-=a[:,:2];out.append(restore(a,m,'flip',size))
    return out

def counts_sweep(rows):
    # All scores are fixed, no geometry is synthesized. Exact continuous
    # thresholds for the single-source controls; fixed 15x15 grid for gates.
    cc={};grid={}
    for i,b in enumerate(rows):
        for m in SINGLE:
            p=b['p'][m];q=pack([b['gt']],[p],[p[:,4]],b['scene'],b['scene'],b['role'])
            cc[i,m]=prefix(q,q['score'])
        for m,source in PAIR.items():
            a=b['p']['raw'];s=b['p'][source]
            c=np.empty((len(GRID),len(GRID),2),dtype=int)
            for x,t0 in enumerate(GRID):
                for y,t1 in enumerate(GRID):
                    c[x,y]=direct_counts(b['gt'],accept(a,s,t0,t1))
            grid[i,m]=c
    return cc,grid

def groups(rows,role,domain):
    return [i for i,b in enumerate(rows) if b['role']==role and (domain=='all' or b['scene'].startswith(domain+':'))]
def cap(rows,ids,budget):
    n=sum(rows[i]['base_tp']+rows[i]['base_fp'] for i in ids);return sum(rows[i]['base_fp'] for i in ids)+int(budget*n)
def subrows(rows,ids):
    ids=set(ids);return [dict(b,role='sub' if i in ids else 'other') for i,b in enumerate(rows)]
def single_counts(cc,ids,m,t):
    return np.sum([at(cc[i,m],t) for i in ids],axis=0,dtype=int) if ids else np.zeros(2,dtype=int)
def choose_single(rows,cc,m,budget):
    ids={d:groups(rows,'tune',d) for d in DOMAINS};assert all(ids.values())
    # Choose the lowest threshold satisfying each domain FP cap.
    # Since prefix FP is monotone, the maximum of the two minima is feasible
    # and maximizes recovered TP within this score ordering.
    t=max(pick(aggregate(subrows(rows,i),cc,m,'sub'),cap(rows,i,budget))[0] for i in ids.values())
    return float(t)
def grid_sum(grid,ids,m):
    return np.sum([grid[i,m] for i in ids],axis=0,dtype=int)
def choose_pair(rows,grid,m,budget,equal=False):
    ids={d:groups(rows,'tune',d) for d in DOMAINS}
    sums={d:grid_sum(grid,i,m) for d,i in ids.items()}
    total=sum(sums.values())
    feasible=np.ones(total.shape[:2],dtype=bool)
    for d,i in ids.items():feasible&=sums[d][:,:,1]<=cap(rows,i,budget)
    if equal:feasible&=np.eye(len(GRID),dtype=bool)
    poss=np.argwhere(feasible);assert len(poss)
    # Maximize TP, then minimize FP; on ties prefer stricter thresholds.
    x,y=max(map(tuple,poss),key=lambda p:(total[p][0],-total[p][1],GRID[p[0]]+GRID[p[1]],GRID[p[0]],GRID[p[1]]))
    return int(x),int(y)

def summarize(rows,cc,grid):
    policy={};result=[];per=[];frontier=[]
    for budget in BUDGETS:
        params={m:choose_single(rows,cc,m,budget) for m in SINGLE}
        params.update({m:choose_pair(rows,grid,m,budget) for m in PAIR})
        params['equal_head']=choose_pair(rows,grid,'shared_head',budget,True)
        def count(ids,m):
            if m in SINGLE:return single_counts(cc,ids,m,params[m])
            source='shared_head' if m=='equal_head' else m
            return grid_sum(grid,ids,source)[params[m]]
        tune=groups(rows,'tune','all')
        selected=max(METHODS,key=lambda m:(count(tune,m)[0],-count(tune,m)[1],-METHODS.index(m)))
        # Policy only contains validation-derived values.
        policy[str(budget)]=dict(method=selected,thresholds={m:[float(GRID[params[m][0]]),float(GRID[params[m][1]])] if m not in SINGLE else [params[m]] for m in METHODS},tune_counts={m:count(tune,m).tolist() for m in METHODS})
        for d in ('all',*DOMAINS):
            ids=groups(rows,'test',d);assert ids
            gt=sum(len(rows[i]['gt']) for i in ids);bt=sum(rows[i]['base_tp'] for i in ids);bf=sum(rows[i]['base_fp'] for i in ids);c=cap(rows,ids,budget)
            for m in METHODS:
                t,f=map(int,count(ids,m))
                if m in SINGLE:
                    _,mt,mf=pick(aggregate(subrows(rows,ids),cc,m,'sub'),c)
                else:
                    source='shared_head' if m=='equal_head' else m
                    a=grid_sum(grid,ids,source);ok=a[:,:,1]<=c
                    if m=='equal_head':ok&=np.eye(len(GRID),dtype=bool)
                    mt,mf=max(map(tuple,a[ok]),key=lambda p:(p[0],-p[1]))
                result.append(dict(domain=d,budget=budget,method=m,threshold=policy[str(budget)]['thresholds'][m],tp=t,fp=f,fn=gt-t,gt=gt,base_tp=bt,base_fp=bf,cap=c,matched_tp=int(mt),matched_fp=int(mf),frames=len(ids)))
                for g in sorted({rows[i]['scene'] for i in ids}):
                    ii=[i for i in ids if rows[i]['scene']==g];p,q=count(ii,m)
                    per.append(dict(domain=d,group=g,budget=budget,method=m,tp=int(p),fp=int(q),gt=sum(len(rows[i]['gt']) for i in ii),base_tp=sum(rows[i]['base_tp'] for i in ii),base_fp=sum(rows[i]['base_fp'] for i in ii),frames=len(ii)))
        for d in ('all',*DOMAINS):
            ids=groups(rows,'tune',d);c=cap(rows,ids,budget)
            for m in METHODS:
                t,f=map(int,count(ids,m));frontier.append(dict(domain=d,budget=budget,method=m,tp=t,fp=f,cap=c))
    return dict(policy=policy,results=result,per_group=per,tune=frontier)

def main(out,weights):
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic();torch.set_num_threads(2);cv2.setNumThreads(2)
    r=requests.get(RECORD,timeout=30);r.raise_for_status();rec=r.json();assert rec['metadata']['license']['id']=='cc-by-4.0'
    files={f['key']:f for f in rec['files']};data=[];audit=[]
    for archive in ('Freight Rail.zip','Metro.zip'):
        a,s=get_records_new(files[archive]);data.extend(a);audit.append(s)
        (out/'acquisition.json').write_text(json.dumps(audit,indent=2))
    print('DUAL_AUDIT',json.dumps(audit),flush=True)
    for d in DOMAINS:
        for role in ('fit','tune','test'):
            rr=[r for r in data if r['group'].startswith(d+':') and r['role']==role]
            assert len({r['group'] for r in rr})>=2 and sum(len(r['gt']) for r in rr)>0,('insufficient',d,role)
    baseline=YOLO(weights);sha=hashlib.sha256(Path(weights).read_bytes()).hexdigest();assert sha==SHA
    fit=[r for r in data if r['role']=='fit']
    specialist,_,training=train_model(weights,fit,'head')
    base=baseline.model.float().eval();adapted=specialist.model.float().eval()
    verify_backbone(base,adapted)
    large=YOLO('yolov8s.pt').model.float().eval()
    val=[r for r in data if r['role']!='fit'];rows,times=collect(val,base,adapted,large)
    cc,grid=counts_sweep(rows);s=summarize(rows,cc,grid)
    meta=dict(training=training,weights_sha256=sha,larger_sha256=hashlib.sha256(Path('yolov8s.pt').read_bytes()).hexdigest(),shared_equivalence=True,train_frames=len(fit),eval_frames=len(val),times=times,grid=list(GRID),seconds=time.monotonic()-start,scope='exploratory MRSI: known date/prefix groups; Metro test filenames disjoint from prior tone sample, no independent date claim')
    (out/'summary.json').write_text(json.dumps(dict(metadata=meta,acquisition=audit,**s),indent=2))
    torch.save(adapted.model[-1].state_dict(),out/'specialist_head.pt')
    (out/'policy.json').write_text(json.dumps(dict(weights_sha256=sha,policy=s['policy'],size=SIZE),indent=2))
    print('DUAL_SUMMARY',json.dumps({k:v for k,v in s.items() if k!='per_group'}),flush=True)
    print('DUAL_META',json.dumps(meta),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--weights',default='yolov8n.pt');a=p.parse_args();main(a.output,a.weights)
