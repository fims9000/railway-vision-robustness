"""Frozen external evaluation of every M8 development fold and seed.

No threshold adaptation or model selection on external data. The same pinned
RAIL-BENCH cohort as the joint-ranking transfer is evaluated for all methods.
"""
import argparse,json,time
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch,zipfile
from ultralytics import YOLO
from railbench_transfer import build_plan,open_archive,LOCKED_PLAN_SHA
from audit_m8_artifacts import COMMIT,EXPECTED,MODES,METHODS,calibrate
from distill_rank import make_student
from joint_rank import forward_raw
from dual_infer import prepare,unpack
from dense_rank import fp_types
from architecture_aggregate import sum_counters
from run_motion import SHA
from run_remaining_groups import LARGE_SHA
from run_support_shard import sha
from support_shards import atomic,digest

def verify_policy(state,result,cal,tune):
    assert state['status']==result['status']=='COMPLETE'
    assert state['commit']==COMMIT and state['base_sha']==SHA
    key=(state['fold'],state['seed'])
    assert key in EXPECTED and key==(result['fold'],result['seed'])
    assert digest(state)==result['fit_sha']
    assert digest(cal)==result['calibration_sha'] and cal==result['calibration']
    assert calibrate(tune,cal['grid'])==cal
    assert set(state['models'])==set(MODES)
    return key

def load_all(root,base):
    runs={};manifests={}
    for path in sorted(root.glob('**/fit_state.json')):
        state=json.loads(path.read_text())
        if state['status']!='COMPLETE':continue
        parent=path.parent
        result=json.loads((parent/'result.json').read_text())
        cal=json.loads((parent/'calibration.json').read_text())
        tune=json.loads((parent/'tune_metrics.json').read_text())
        key=verify_policy(state,result,cal,tune)
        assert key not in runs,('ambiguous completed artifact',key)
        for mm in result['manifests'].values():
            for g,v in mm.items():
                if g in manifests:assert v==manifests[g],('different source bytes',g)
                else:manifests[g]=v
        models={}
        for m in MODES:
            w=parent/'weights'/(m+'.pt')
            record=state['models'][m]
            assert sha(w)==record['sha256'] and record['frozen_state_verified'] and record['reopen_verified']
            net,c=make_student(base,m,key[1])
            payload=torch.load(w,map_location='cpu',weights_only=True)
            net.load_state_dict(payload['model'],strict=True)
            if c is not None:c.load_state_dict(payload['correction'],strict=True)
            else:assert payload['correction'] is None
            models[m]=(net.eval(),c)
        runs[key]=dict(models=models,calibration=cal,fit_sha=digest(state),calibration_sha=digest(cal))
    assert set(runs)==EXPECTED and len(manifests)==11
    return runs

def policy_points(cal):
    pts={'raw25':('raw',.25),'larger25':('larger',.25)}
    for m in METHODS:
        q=cal['methods'][m]
        pts[m]=(m,q['threshold'])
        pts[m+'_pooled']=(m,q['pooled_threshold'])
    pts['selected']=pts[cal['selected']]
    return pts

def add_predictions(groups,rows,boxes,method,points):
    for r,b in zip(rows,boxes):
        g=groups.setdefault(r['group'],{})
        for name,(m,t) in points.items():
            if m!=method:continue
            ct=dict(fp_types(r['gt'],b[b[:,4]>=t]),gt=len(r['gt']),frames=1)
            g[name]=sum_counters((g.get(name,{}),ct))

def run(args,f,z,plan,rows):
    torch.set_num_threads(2);cv2.setNumThreads(2)
    assert sha(args.weights)==SHA
    base=YOLO(str(args.weights)).model.float().eval()
    for p in base.parameters():p.requires_grad_(False)
    large=YOLO('yolov8s.pt').model.float().eval();assert sha('yolov8s.pt')==LARGE_SHA
    runs=load_all(args.models,base)
    identities={}
    for key,v in sorted(runs.items()):
        name=f'{key[0]}:{key[1]}';identities[name]=dict(fit_sha=v['fit_sha'],calibration_sha=v['calibration_sha'],points=policy_points(v['calibration']),selected=v['calibration']['selected'])
    out=dict(status='INCOMPLETE',plan_sha=digest(plan),shard=args.index,ids=[r['id'] for r in rows],done=[],runs=identities)
    for v in out['runs'].values():v['groups']={}
    atomic(args.output,out)
    for i in range(0,len(rows),4):
        batch=rows[i:i+4]
        f.prefetch(z,[r['info'] for r in batch]);ims=[]
        for r in batch:
            im=cv2.imdecode(np.frombuffer(z.read(r['info']),dtype=np.uint8),cv2.IMREAD_COLOR)
            assert im is not None and im.shape[:2]==(r['height'],r['width'])
            ims.append(im)
        f.blocks.clear()
        X,meta=prepare(ims,896)
        with torch.no_grad():
            raw=unpack(base(X)[0],meta,896);larger=unpack(large(X)[0],meta,896)
            for key,v in sorted(runs.items()):
                name=f'{key[0]}:{key[1]}';record=out['runs'][name]
                pts=record['points'];groups=record['groups']
                add_predictions(groups,batch,raw,'raw',pts);add_predictions(groups,batch,larger,'larger',pts)
                for m,(net,c) in v['models'].items():
                    pred=net(X)[0] if c is None else forward_raw(net,X,c)[0]
                    add_predictions(groups,batch,unpack(pred,meta,896),m,pts)
        out['done'].extend(r['id'] for r in batch);out['received_bytes']=f.received
        atomic(args.output,out);print('M8_EXTERNAL_PROGRESS',args.index,len(out['done']),len(rows),flush=True)
    assert out['done']==out['ids']
    out['status']='COMPLETE';atomic(args.output,out)
    print('M8_EXTERNAL_COMPLETE',args.index,len(rows),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    locked=json.loads(args.plan.read_text());assert digest(locked)==LOCKED_PLAN_SHA
    f=open_archive(3500)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:
            plan,shards=build_plan(z);assert plan==locked
            assert 0<=args.index<len(shards)
            run(args,f,z,plan,shards[args.index])
    finally:f.session.close()
if __name__=='__main__':main()
