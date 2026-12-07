"""Train compact input adaptation and frozen-backbone detection head on real MRSI.
All evaluation roles and selection fixed before training. No raw image artifacts.
"""
import argparse,json,hashlib,time,re,zipfile,copy,random
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
from types import SimpleNamespace
import cv2,numpy as np,requests,torch
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT
from audit_mrsi import RECORD
from run_mrsi import CachedZip,select
from run_bounded_mrsi import parse_metro,pack
from run_motion import prefix,at,aggregate,pick,SHA
from phase import letterbox,restore
from tone_adapter import Tone,native_loss

FIT={'20201120','20201224','20210305'}
TUNE={'20201106','20210115'}
TEST={'20201113','20210226'}
METHODS=['raw','gamma','tone','head','larger']
BUDGETS=(0.,.01,.02)
TRAIN_SIZE=640
EVAL_SIZE=896
EPOCHS=4
BATCH=4

def key(x):return hashlib.sha256(('tone-adapt-v1:'+str(x)).encode()).hexdigest()

class RespectfulZip(CachedZip):
    def fetch(self,start,end):
        # Honor ordinary rate-limit responses; do not bypass restrictions.
        for attempt in range(3):
            try:return super().fetch(start,end)
            except RuntimeError as e:
                if 'HTTP 429' not in str(e) and 'HTTP 503' not in str(e):raise
                if attempt==2:raise
                time.sleep(20*(attempt+1))

def get_records(file):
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
                pool=sorted(groups[g],key=lambda x:key(x[0]))[:16]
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
                v=pos[:8]+neg[:4];left=pos[8:]+neg[4:]
                chosen+=v+left[:max(0,12-len(v))]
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

def make_input(records,size):
    imgs=[];masks=[];metas=[];boxes=[];idx=[]
    for i,r in enumerate(records):
        a,m=letterbox(r['im'],size);x,y,sx,sy,w,h=m
        mask=np.zeros((size,size),np.float32);mask[y:y+round(h*sy),x:x+round(w*sx)]=1
        imgs.append(a[:,:,::-1].copy());masks.append(mask);metas.append(m)
        g=r['gt'][:,2:6].copy()
        if len(g):
            g[:,0]=(g[:,0]+g[:,2]/2)*sx+x;g[:,1]=(g[:,1]+g[:,3]/2)*sy+y;g[:,2]*=sx;g[:,3]*=sy
            boxes.extend(g/size);idx.extend([i]*len(g))
    X=torch.from_numpy(np.stack(imgs)).permute(0,3,1,2).float()/255.
    M=torch.from_numpy(np.stack(masks))[:,None]
    return X,M,metas,dict(batch_idx=torch.tensor(idx,dtype=torch.float32),cls=torch.zeros((len(idx),1)),bboxes=torch.tensor(np.asarray(boxes).reshape(-1,4),dtype=torch.float32))

def train_model(weights,fit,kind):
    torch.manual_seed(42);net=YOLO(weights);m=net.model.float().eval()
    m.args=SimpleNamespace(**DEFAULT_CFG_DICT)
    for p in m.parameters():p.requires_grad_(False)
    adapter=Tone()
    if kind=='head':
        for p in m.model[-1].parameters():p.requires_grad_(True)
        params=[p for p in m.model[-1].parameters() if p.requires_grad];lr=1e-4
    else:params=list(adapter.parameters());lr=.03
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=1e-4)
    start=time.monotonic();losses=[];initial=[p.detach().clone() for p in params]
    for e in range(EPOCHS):
        order=np.random.default_rng(42+e).permutation(len(fit));vv=[]
        for i in range(0,len(order),BATCH):
            rows=[fit[j] for j in order[i:i+BATCH]];X,M,_,targets=make_input(rows,TRAIN_SIZE)
            opt.zero_grad(set_to_none=True)
            z=adapter(X,M) if kind=='tone' else X
            loss=native_loss(m,dict(img=z,**targets))
            if kind=='tone':loss=loss+.01*adapter.weight.square().mean()
            assert torch.isfinite(loss) and loss.requires_grad
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,10.)
            assert torch.isfinite(norm)
            opt.step();vv.append(float(loss.detach())/len(rows))
        losses.append(float(np.mean(vv)));print('TRAIN',kind,e+1,losses[-1],flush=True)
    delta=float(sum((p.detach()-a).square().sum() for p,a in zip(params,initial)).sqrt());assert delta>0
    return net,adapter,dict(kind=kind,epochs=EPOCHS,trainable=sum(p.numel() for p in params),losses=losses,parameter_delta_l2=delta,seconds=time.monotonic()-start)

def infer(net,adapter,kind,records,size=EVAL_SIZE):
    X,M,metas,_=make_input(records,size)
    # No gradient or labels at inference; only preprocessing and normal predict.
    with torch.no_grad():
        if kind=='tone':X=adapter(X,M)
        elif kind=='gamma':X=torch.where(M.bool(),X.pow(.65),X)
    ims=[np.ascontiguousarray(a) for a in (X.permute(0,2,3,1).numpy()*255).round().clip(0,255).astype(np.uint8)[:,:,:,::-1]]
    rr=net.predict(ims,imgsz=size,conf=.01,iou=.6,classes=[0],device='cpu',max_det=300,verbose=False)
    pp=[]
    for r,m in zip(rr,metas):
        b=r.boxes.xyxy.cpu().numpy().copy();b[:,2:]-=b[:,:2]
        pp.append(restore(np.c_[b,r.boxes.conf.cpu().numpy()],m,'raw',size))
    assert len(pp)==len(records)
    return pp

def evaluate(data,cc,domain,policy=None):
    if policy is None:
        d=[b for b in data if b['role']=='tune'];assert d
        bt=sum(b['base_tp'] for b in d);bf=sum(b['base_fp'] for b in d);policy={}
        for budget in BUDGETS:
            cap=bf+int(budget*(bt+bf));p={m:pick(aggregate(data,cc,m,'tune'),cap) for m in METHODS}
            selected=max(METHODS,key=lambda m:(p[m][1],-p[m][2],-METHODS.index(m)))
            policy[str(budget)]=dict(method=selected,thresholds={m:p[m][0] for m in METHODS},tune_counts={m:[int(p[m][1]),int(p[m][2])] for m in METHODS})
    ids=[i for i,b in enumerate(data) if b['role']=='test' and (domain=='all' or b['scene'].startswith(domain+':'))]
    assert ids
    test=[data[i] for i in ids];bt=sum(b['base_tp'] for b in test);bf=sum(b['base_fp'] for b in test);gt=sum(b['gt'] for b in test)
    sub=[dict(b,role='test' if i in ids else 'other') for i,b in enumerate(data)];rows=[];per=[]
    for budget in BUDGETS:
        cap=bf+int(budget*(bt+bf))
        for m in METHODS:
            th=policy[str(budget)]['thresholds'][m];groups=defaultdict(Counter)
            for i in ids:
                b=data[i];t,f=at(cc[i,m],th);groups[b['scene']].update(dict(tp=t,fp=f,gt=b['gt'],base_tp=b['base_tp'],base_fp=b['base_fp']))
            tp=sum(x['tp'] for x in groups.values());fp=sum(x['fp'] for x in groups.values())
            _,mt,mf=pick(aggregate(sub,cc,m,'test'),cap)
            # Oracle proposal ceiling, all scored candidates >= .01.
            ceiling=sum(at(cc[i,m],0)[0] for i in ids)
            rows.append(dict(method=m,budget=budget,threshold=th,tp=tp,fp=fp,fn=gt-tp,matched_tp=int(mt),matched_fp=int(mf),cap=cap,proposal_ceiling=ceiling))
            per.extend(dict(group=g,method=m,budget=budget,**dict(a)) for g,a in groups.items())
    return dict(domain=domain,base_tp=bt,base_fp=bf,gt=gt,test_frames=len(ids),policy=policy,results=rows,per_group=per)

def main(out,weights):
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic();torch.set_num_threads(2);cv2.setNumThreads(2)
    r=requests.get(RECORD,timeout=30);r.raise_for_status();rec=r.json();assert rec['metadata']['license']['id']=='cc-by-4.0'
    files={f['key']:f for f in rec['files']};data=[];audit=[]
    for archive in ('Freight Rail.zip','Metro.zip'):
        try:
            a,s=get_records(files[archive]);data.extend(a);audit.append(s)
        except Exception as e:audit.append(dict(archive=archive,error=type(e).__name__+': '+str(e)[:300]))
        (out/'acquisition.json').write_text(json.dumps(audit,indent=2))
    print('ADAPT_AUDIT',json.dumps(audit),flush=True)
    for role in ('fit','tune','test'):
        a=[r for r in data if r['role']==role];assert len({r['group'] for r in a})>=2 and sum(len(r['gt']) for r in a)>0,('insufficient',role)
    assert all(len({r['group'] for r in data if r['role']==role and r['group'].startswith('M:')})>=2 for role in ('fit','tune','test')),'insufficient Metro groups'
    fit=[r for r in data if r['role']=='fit']
    baseline=YOLO(weights);sha=hashlib.sha256(Path(weights).read_bytes()).hexdigest();assert sha==SHA
    tone_net,tone,tm=train_model(weights,fit,'tone')
    head_net,_,hm=train_model(weights,fit,'head')
    large=YOLO('yolov8s.pt');large_sha=hashlib.sha256(Path('yolov8s.pt').read_bytes()).hexdigest()
    nets={'raw':(baseline,None),'gamma':(baseline,None),'tone':(tone_net,tone),'head':(head_net,None),'larger':(large,None)}
    rows=[];cc={};timing=Counter()
    val=[r for r in data if r['role']!='fit']
    for k in range(0,len(val),BATCH):
        batch=val[k:k+BATCH];results={}
        for kind,(net,a) in nets.items():
            t=time.monotonic();results[kind]=infer(net,a,kind,batch);timing[kind]+=time.monotonic()-t
        for j,r in enumerate(batch):
            i=len(rows);row=dict(scene=r['group'],role=r['role'],gt=len(r['gt']))
            for m,p in results.items():
                b=pack([r['gt']],[p[j]],[p[j][:,4]],r['group'],r['group'],r['role']);cc[i,m]=prefix(b,b['score'])
                if m=='raw':row['base_tp'],row['base_fp']=at(cc[i,m],.25)
            rows.append(row)
        print('ADAPT_BATCH',len(rows),'of',len(val),flush=True)
    summary=evaluate(rows,cc,'all');policy=summary['policy']
    result=[summary,evaluate(rows,cc,'F',policy),evaluate(rows,cc,'M',policy)]
    for s in result:print('ADAPT_SUMMARY',json.dumps({k:v for k,v in s.items() if k!='per_group'}),flush=True)
    meta=dict(train=tm,head=hm,tone_weights=tone.weight.detach().tolist(),timing=dict(timing),base_sha256=sha,larger_sha256=large_sha,train_frames=len(fit),eval_frames=len(val),seconds=time.monotonic()-start,scope='exploratory previously inspected MRSI source groups, new small Metro filename-hash sample; no independent railway validation or safety claim')
    (out/'summary.json').write_text(json.dumps(dict(metadata=meta,results=result,acquisition=audit),indent=2))
    print('ADAPT_META',json.dumps(meta),flush=True)
    torch.save(tone.state_dict(),out/'tone.pt')
    # No raw images, labels, or per-box predictions exported.
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--weights',default='yolov8n.pt');a=p.parse_args();main(a.output,a.weights)
