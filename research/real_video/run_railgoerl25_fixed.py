"""Fixed model prediction cache and evaluation against separately reviewed annotations.
No pseudo GT. Never select thresholds on this sample."""
import argparse,json,hashlib,time
from pathlib import Path
from collections import Counter,defaultdict
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_object_window_confirmation import Detector
from object_window_recheck import projections,pool
from object_window_confirmation import recheck,output,MEAN_SCHEDULE
from run_cached_window_confirmation import plain,verify_local
from run_temporal_fuzzy import metric
from temporal_features_fuzzy import SIZE
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from prepare_railgoerl25 import digest,write

POLICY={'raw40':(None,.4),'raw':(None,.3999970257282257),
    'crop_only':(.4,.7558545470237732),'mean_shared':(.4,.6506147797651),
    'minimum':(.4,.5939708948135376),'product':(.4,.27288859672597887),
    'mean_full':(.4,.6958563149635042),'mean_crop_only':(.4,.757636547088623),
    'product_confirm':(.4,.8154366642206134),'mean_confirm_shared':(.4,.8604618965247037),
    'mean_confirm_full':(.4,.8725098748384278)}

def manifest(path):
    m=json.loads(path.read_text());h=m.pop('manifest_sha')
    assert digest(m)==h
    m['manifest_sha']=h
    assert m['schema']==1 and m['source']['package']=='3e431e45-4889-41e2-a5f5-503ec48045ad'
    assert len({v['id'] for v in m['frames']})==len({v['sha256'] for v in m['frames']})==len(m['frames'])
    return m

def group_frames(m):
    groups=defaultdict(list)
    for r in m['frames']:groups[r['clip']].append(r)
    for k,rr in sorted(groups.items()):
        assert len(rr)==m['window'] and len({r['source_group'] for r in rr})==1
        assert len({(r['width'],r['height'],r['index_step']) for r in rr})==1
        assert all(b['source_index']-a['source_index']==a['index_step'] for a,b in zip(rr,rr[1:]))
        yield k,rr

def predictions(raw,local):
    raw=np.asarray(raw,float).reshape(-1,5)
    v={k:[dict(r,box=np.asarray(r['box'],float),seed=np.asarray(r['seed'],float)) for r in q] for k,q in local.items()}
    out={}
    for method,(b,t) in POLICY.items():
        out[method]=raw[raw[:,4]>=t] if b is None else output(raw,v['mean' if method in MEAN_SCHEDULE else 'product'],b,method,t)
    return out

def capture(root,weights,dst):
    m=manifest(root/'manifest.json');assert sha(weights)==LARGE_SHA
    model=YOLO(str(weights)).model.float().eval()
    for v in model.parameters():v.requires_grad_(False)
    before={n:v.detach().clone() for n,v in model.state_dict().items()};det=Detector(model)
    torch.set_num_threads(2);cv2.setNumThreads(2)
    result=dict(status='INCOMPLETE',manifest_sha=m['manifest_sha'],weights_sha=LARGE_SHA,policy=POLICY,
        scope='Unlabeled frozen model diagnostic; no TP, FP, FN or accuracy claims.',clips=[],counts=Counter())
    write(dst,result)
    for k,rr in group_frames(m):
        ims=[];raw=[];metas=[];t0=time.monotonic()
        for r in rr:
            b=(root/r['image']).read_bytes();assert hashlib.sha256(b).hexdigest()==r['sha256']
            im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            assert im is not None and im.shape[:2]==(r['height'],r['width'])
            p,meta=det.infer(im,SIZE);ims.append(im);raw.append(p);metas.append(meta)
        pp=projections(ims,raw);rows=[];counts=Counter();diag=Counter()
        for t,(r,im,p,meta) in enumerate(zip(rr,ims,raw,metas)):
            h,w=im.shape[:2];q,d=pool(p,pp[t],t,w,h);diag.update(d)
            schedules,local,d=recheck(im,q,lambda a,b:det.infer(a,b)[0]);diag.update(d)
            record=plain(dict(id=r['id'],sha256=r['sha256'],meta=meta,raw=p,schedules=schedules,local=local))
            verify_local(record['schedules'],record['local'])
            o=predictions(record['raw'],record['local'])
            for method,v in o.items():counts[method]+=len(v)
            rows.append(record)
        result['clips'].append(dict(clip=k,frames=rows,diagnostics=plain(diag),counts=dict(counts),seconds=time.monotonic()-t0))
        result['counts'].update(counts);write(dst,result)
        print('RAILGOERL25_PREDICTIONS',k,len(rows),json.dumps(dict(counts)),flush=True)
    assert all(torch.equal(v,before[n]) for n,v in model.state_dict().items())
    result.update(status='COMPLETE_UNLABELED',frozen_verified=True)
    write(dst,result);print('RAILGOERL25_CAPTURE_COMPLETE',len(m['frames']),json.dumps(dict(result['counts'])),flush=True)

def validate_review(m,l):
    assert l['schema']==1 and l['manifest_sha']==m['manifest_sha'] and l['reviewer'].strip()
    assert len(l['frames'])==len(m['frames'])
    out={}
    for r,v in zip(m['frames'],l['frames']):
        assert r['id']==v['id'] and r['sha256']==v['sha256'] and v['reviewed'] is True
        assert isinstance(v['boxes'],list)
        gt=[]
        for i,b in enumerate(v['boxes']):
            assert b['kind'] in ('person','ignore')
            x,y,w,h=[b[k] for k in ('x','y','w','h')]
            assert all(type(a)==int for a in (x,y,w,h)) and min(x,y)>=0 and min(w,h)>0
            assert x+w<=r['width'] and y+h<=r['height']
            gt.append([r['source_index'],i,x,y,w,h,1,1 if b['kind']=='person' else 8,1])
        out[r['id']]=np.asarray(gt,float).reshape(-1,9)
    return out

def evaluate(mp,cache,review,dst):
    m=manifest(mp);l=json.loads(review.read_text());gt=validate_review(m,l)
    e=json.loads(cache.read_text())
    assert e['status']=='COMPLETE_UNLABELED' and e['frozen_verified'] and e['manifest_sha']==m['manifest_sha'] and e['weights_sha']==LARGE_SHA
    assert e['policy']=={k:list(v) for k,v in POLICY.items()}
    totals={k:Counter() for k in POLICY};groups=defaultdict(lambda:{k:Counter() for k in POLICY})
    seen=set();expected=dict(group_frames(m));assert len(e['clips'])==len(expected)
    for c in e['clips']:
        rr=expected[c['clip']];assert len(c['frames'])==len(rr)
        for r,v in zip(rr,c['frames']):
            assert r['id']==v['id'] and r['sha256']==v['sha256'] and r['id'] not in seen;seen.add(r['id'])
            verify_local(v['schedules'],v['local'])
            for method,p in predictions(v['raw'],v['local']).items():
                q,_=metric(gt[r['id']],p,v['meta'],False)
                totals[method].update(q);groups[r['source_group']][method].update(q)
    assert seen==set(gt)
    a=totals['minimum'];base=totals['raw']
    controls=('crop_only','mean_shared','mean_full','mean_crop_only','product','product_confirm','mean_confirm_shared','mean_confirm_full')
    gate=dict(extra_tp=a['tp']>base['tp'],no_fp_increase=a['fp']<=base['fp'],
        no_group_regression=all(v['minimum']['tp']>=v['raw40']['tp'] and v['minimum']['fp']<=v['raw40']['fp'] for v in groups.values()),
        beats_controls=all(a['tp']>=totals[k]['tp'] and a['fp']<=totals[k]['fp'] and (a['tp']>totals[k]['tp'] or a['fp']<totals[k]['fp']) for k in controls))
    write(dst,dict(status='REVIEWED_SAMPLE_EVALUATED',scope='Fixed thresholds on external sampled source; annotation accuracy, source-video identities and cadence require independent verification; no operational safety claim.',
        manifest_sha=m['manifest_sha'],review_sha=digest(l),prediction_sha=digest(e),totals=totals,groups=groups,gate=gate,eligible=all(gate.values())))
def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='mode',required=True)
    a=s.add_parser('capture')
    for k in ('root','weights','output'):a.add_argument('--'+k,type=Path,required=True)
    a=s.add_parser('evaluate')
    for k in ('manifest','cache','review','output'):a.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.mode=='capture':capture(a.root,a.weights,a.output)
    else:evaluate(a.manifest,a.cache,a.review,a.output)
if __name__=='__main__':main()
