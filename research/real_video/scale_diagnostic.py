"""Frozen scale diagnosis on the already inspected RAIL-BENCH cohort.

No training, threshold fitting, or new independent-test claim. Compare
4 x 896 tiles against 1792 full frame at identical nominal input pixels.
"""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np
from visual import iou
from railbench_diagnostics import capacity,dense_geometry,merge

GRID=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.65,.8,.9,1.01)
VIEWS={'raw':('full896','full1280','full1792','tile896'),
       'larger':('full896','full1280','full1792','tile896'),
       'M7':('full896','full1792','tile896')}
POINTS={'raw':{'raw25':.25,'raw30':.3},'larger':{'larger25':.25,'larger40':.4},
        'M7':{'M7':.65,'M7_pooled':.4}}
PIXELS={'full896':896**2,'full1280':1280**2,'full1792':1792**2,'tile896':4*896**2}

def tile_windows(w,h,overlap=.25):
    assert w>=4 and h>=4 and 0<=overlap<.5
    tw=int(np.ceil(w/(2-overlap)));th=int(np.ceil(h/(2-overlap)))
    return [(x,y,x+tw,y+th) for y in (0,h-th) for x in (0,w-tw)]

def global_nms(parts,windows,threshold=.6,max_det=300):
    assert len(parts)==len(windows)
    rows=[]
    for p,(x,y,_,_) in zip(parts,windows):
        b=np.asarray(p,float).reshape(-1,5).copy()
        b[:,:2]+=[x,y];rows.append(b)
    p=np.vstack(rows)
    order=np.argsort(-p[:,4],kind='stable')
    selected=[]
    while len(order) and len(selected)<max_det:
        i=order[0];selected.append(i)
        remain=order[1:]
        order=remain[iou(p[i:i+1,:4],p[remain,:4])[0]<=threshold]
    return p[selected].reshape(-1,5)

def decode(pred,meta,offset=(0,0)):
    b,valid,scores=dense_geometry(pred,meta)
    b=b[valid];scores=scores[valid];b[:,:2]+=offset
    person=scores[:,0]>.01
    return b,person,person&(scores.argmax(1)==0)

def geometry_capacity(gt,parts,post,ref_scale):
    g=gt[:,2:6]
    b=np.concatenate([x[0] for x in parts],axis=0)
    person=np.concatenate([x[1] for x in parts]);winner=np.concatenate([x[2] for x in parts])
    e=iou(g,b)>=.5;ep=iou(g,post[:,:4])>=.5
    ed=dict(geometry=e,person_score=e[:,person],person_winner=e[:,winner],post_nms=ep)
    c={k:capacity(v) for k,v in ed.items()}
    assert len(g)>=c['geometry']>=c['person_score']>=c['person_winner']>=c['post_nms'],c
    heights=g[:,3]*ref_scale
    sizes={}
    for n,mask in [('small_h32',heights<32),('medium_h32_96',(heights>=32)&(heights<96)),('large_h96',heights>=96)]:
        sizes[n]=dict(gt=int(mask.sum()),coverage={k:int((v.any(1)&mask).sum()) for k,v in ed.items()})
    return dict(gt=len(gt),frames=1,capacity=c,size_coverage=sizes,post_nms_candidates=len(post))

def run(args):
    import cv2,torch
    from railbench_transfer import load_joint_models,open_archive,build_plan,LOCKED_PLAN_SHA
    from dual_infer import prepare,unpack
    from joint_rank import forward_raw
    from dense_rank import fp_types
    from run_dual_head import direct_counts
    from support_shards import atomic,digest
    torch.set_num_threads(2);cv2.setNumThreads(2)
    locked=json.loads(args.plan.read_text());assert digest(locked)==LOCKED_PLAN_SHA
    prev=json.loads(args.previous.read_text())
    assert prev['status']=='COMPLETE' and prev['plan_sha']==LOCKED_PLAN_SHA
    assert prev['ids']==prev['done']==locked['shards'][args.index]['ids']
    allmodels=load_joint_models(args)
    models={k:allmodels[k] for k in VIEWS};del allmodels
    result=dict(status='INCOMPLETE',shard=args.index,plan_sha=LOCKED_PLAN_SHA,
                ids=prev['ids'],done=[],groups={},timing={},pixels=PIXELS,
                scope='Post-hoc scale diagnosis only; not an independent evaluation or selected deployment policy.')
    atomic(args.output,result)
    def infer(m,images,size):
        net,c=models[m]
        X,meta=prepare(images,size)
        p=net(X)[0] if c is None else forward_raw(net,X,c)[0]
        post=unpack(p,meta,size)
        return p,meta,post
    def add(m,view,r,parts,post,scale):
        name=m+'_'+view
        stats=geometry_capacity(r['gt'],parts,post,scale)
        fixed={k:dict(fp_types(r['gt'],post[post[:,4]>=t]),gt=len(r['gt']),frames=1) for k,t in POINTS[m].items()}
        assert all(v['tp']<=stats['capacity']['post_nms'] for v in fixed.values())
        entry=result['groups'].setdefault(r['group'],{}).setdefault(name,dict(geometry={},fixed={},grid=[[0,0] for t in GRID]))
        merge(entry['geometry'],stats);merge(entry['fixed'],fixed)
        a=np.asarray([direct_counts(r['gt'],post[post[:,4]>=t]) for t in GRID],int)
        entry['grid']=(np.array(entry['grid'])+a).tolist()
    f=open_archive(3500)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:
            plan,ss=build_plan(z);assert plan==locked
            rows=ss[args.index]
            for i in range(0,len(rows),4):
                batch=rows[i:i+4]
                f.prefetch(z,[r['info'] for r in batch]);ims=[]
                for r in batch:
                    im=cv2.imdecode(np.frombuffer(z.read(r['info']),np.uint8),cv2.IMREAD_COLOR)
                    assert im is not None and im.shape[:2]==(r['height'],r['width'])
                    ims.append(im)
                f.blocks.clear()
                with torch.no_grad():
                    for m,views in VIEWS.items():
                        t=time.monotonic();p,meta,post=infer(m,ims,896)
                        result['timing'][m+'_full896']=result['timing'].get(m+'_full896',0.)+time.monotonic()-t
                        for j,r in enumerate(batch):
                            add(m,'full896',r,[decode(p[j].cpu().numpy(),meta[j])],post[j],meta[j][3])
                        for view in views[1:]:
                            for j,r in enumerate(batch):
                                im=ims[j];t=time.monotonic()
                                if view=='tile896':
                                    windows=tile_windows(r['width'],r['height'])
                                    crops=[im[y:y2,x:x2] for x,y,x2,y2 in windows]
                                    q,mm,bb=infer(m,crops,896)
                                    merged=global_nms(bb,windows)
                                    elapsed=time.monotonic()-t
                                    parts=[decode(q[k].cpu().numpy(),mm[k],windows[k][:2]) for k in range(4)]
                                else:
                                    size=int(view[4:]);q,mm,bb=infer(m,[im],size)
                                    merged=bb[0];elapsed=time.monotonic()-t
                                    parts=[decode(q[0].cpu().numpy(),mm[0])]
                                key=m+'_'+view
                                result['timing'][key]=result['timing'].get(key,0.)+elapsed
                                add(m,view,r,parts,merged,meta[j][3])
                result['done'].extend(r['id'] for r in batch);atomic(args.output,result)
                print('SCALE_PROGRESS',args.index,len(result['done']),len(rows),flush=True)
    finally:f.session.close()
    assert result['done']==result['ids']
    for g,v in result['groups'].items():
        for m in VIEWS:
            for name in POINTS[m]:
                assert v[m+'_full896']['fixed'][name]==prev['groups'][g][name],('baseline changed',g,name)
    result['status']='COMPLETE';atomic(args.output,result)
    print('SCALE_COMPLETE',args.index,len(result['done']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True)
    for k in ('plan','weights','joint','reference','dense','calibration','previous','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
