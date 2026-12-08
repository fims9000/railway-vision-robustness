"""Aggregate-only checkpoints. No images, GT boxes or predicted boxes exported."""
import hashlib,json,os
from pathlib import Path
import numpy as np
from cross_support import MODES,GRID
TUNE=('F:7.19','F:7.24','M:20201106','M:20210115')
TEST=('F:7.11','F:7.28','F:7.31','F:8.6','M:20201112','M:20201113','M:20210226')
CONTROLS=('raw','raw_tuned','head','shared_head','larger','larger25','raw1280_25','pretrained_ensemble')
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def atomic(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False))
    os.replace(tmp,path)
def init(identity,ids):
    assert len(set(ids))==len(ids) and ids
    return dict(schema=1,identity=identity,ids=ids,done={},counts={},grid={m:np.zeros((len(GRID),len(GRID),2),dtype=int).tolist() for m in MODES} if identity['role']=='tune' else {},frames=0,gt=0,errors=[],status='INCOMPLETE')
def load_best(paths,identity,ids):
    fresh=init(identity,ids);valid=[fresh]
    for path in paths:
        x=json.loads(Path(path).read_text())
        if x.get('identity')!=identity or x.get('ids')!=ids:continue
        assert x['schema']==1 and set(x['done'])<=set(ids)
        assert x['frames']==sum(v=='scored' for v in x['done'].values())
        assert x['status']!='COMPLETE' or len(x['done'])==len(ids)
        valid.append(x)
    return max(valid,key=lambda x:(len(x['done']),x['status']=='COMPLETE'))
def add_frame(x,id,gt,counts,grid=None):
    assert id in x['ids'] and id not in x['done'] and gt>=0
    role=x['identity']['role']
    assert set(counts)==({'raw'} if role=='tune' else set(CONTROLS)|{'support_'+m for m in MODES}|{'selected'})
    for m,(tp,fp) in counts.items():
        tp=int(tp);fp=int(fp);assert 0<=tp<=gt and fp>=0
        v=x['counts'].setdefault(m,dict(tp=0,fp=0,fn=0,gt=0,frames=0))
        v['tp']+=tp;v['fp']+=fp;v['fn']+=gt-tp;v['gt']+=gt;v['frames']+=1
    if role=='tune':
        assert set(grid)==set(MODES)
        for m,v in grid.items():
            a=np.asarray(v,dtype=int);assert a.shape==(len(GRID),len(GRID),2) and (a>=0).all() and (a[:,:,0]<=gt).all()
            x['grid'][m]=(np.asarray(x['grid'][m])+a).tolist()
    x['frames']+=1;x['gt']+=int(gt);x['done'][id]='scored'
def exclude(x,id,reason):
    assert id in x['ids'] and id not in x['done'] and reason!='scored'
    x['done'][id]=reason
def complete(x):
    x['status']='COMPLETE' if len(x['done'])==len(x['ids']) and x['frames']>0 else 'INCOMPLETE'
    return x['status']=='COMPLETE'
def choose_shards(paths,groups,role,calibration_sha=None):
    selected={}
    for p in paths:
        x=json.loads(Path(p).read_text());i=x['identity'];g=i['group']
        if i['role']!=role or g not in groups or i.get('calibration_sha')!=calibration_sha:continue
        if x['status']!='COMPLETE' or not x['frames'] or len(x['done'])!=len(x['ids']):continue
        if g in selected:
            old=selected[g]
            assert x['identity']==old['identity'] and x['ids']==old['ids'] and x['counts']==old['counts'] and x['grid']==old['grid'],'conflicting complete shards '+g
        else:selected[g]=x
    if set(selected)!=set(groups):raise RuntimeError('incomplete groups: '+str(sorted(set(groups)-set(selected))))
    result=[selected[g] for g in groups]
    assert len({x['identity']['model_sha'] for x in result})==1
    assert len({x['identity']['source_policy_sha'] for x in result})==1
    return result
def calibrate(shards):
    assert tuple(x['identity']['group'] for x in shards)==TUNE
    assert all(x['status']=='COMPLETE' and x['identity']['role']=='tune' for x in shards)
    assert all(sum(x['gt'] for x in shards if x['identity']['group'].startswith(d+':'))>0 for d in ('F','M'))
    caps=np.array([x['counts']['raw']['fp'] for x in shards]);result={}
    for m in MODES:
        counts=np.array([x['grid'][m] for x in shards],dtype=int)
        feasible=(counts[:,:,:,1]<=caps[:,None,None]).all(0)
        totals=counts.sum(0)
        i,j=max(map(tuple,np.argwhere(feasible)),key=lambda k:(totals[k][0],-totals[k][1],GRID[k[0]]+GRID[k[1]],GRID[k[0]],GRID[k[1]]))
        result[m]=dict(thresholds=[GRID[i],GRID[j]],tp=int(totals[i,j,0]),fp=int(totals[i,j,1]),per_group=[dict(group=g,tp=int(counts[k,i,j,0]),fp=int(counts[k,i,j,1]),cap=int(caps[k])) for k,g in enumerate(TUNE)])
    chosen=max(MODES,key=lambda m:(result[m]['tp'],-result[m]['fp'],-MODES.index(m)))
    return dict(selected=chosen,modes=result,grid=list(GRID),groups=list(TUNE),model_sha=shards[0]['identity']['model_sha'],source_policy_sha=shards[0]['identity']['source_policy_sha'],shard_ids=[digest(dict(identity=x['identity'],ids=x['ids'],done=x['done'],grid=x['grid'])) for x in shards])
def summarize(shards,cal,groups=TEST):
    assert tuple(x['identity']['group'] for x in shards)==groups
    assert all(x['identity']['calibration_sha']==digest(cal) and x['identity']['model_sha']==cal['model_sha'] and x['identity']['source_policy_sha']==cal['source_policy_sha'] for x in shards)
    totals={};per=[]
    for x in shards:
        assert x['status']=='COMPLETE'
        for m,v in x['counts'].items():
            per.append(dict(group=x['identity']['group'],method=m,**v))
            t=totals.setdefault(m,dict(tp=0,fp=0,fn=0,gt=0,frames=0))
            for k,val in v.items():t[k]+=val
    a,b=totals['raw'],totals['selected']
    gain_groups=[x['identity']['group'] for x in shards if x['counts']['selected']['tp']>x['counts']['raw']['tp'] and x['counts']['selected']['fp']<=x['counts']['raw']['fp']]
    return dict(calibration=cal,totals=totals,per_group=per,gain_groups=gain_groups,pooled_gain=b['tp']-a['tp'],pooled_extra_fp=b['fp']-a['fp'],all_groups_nonincreasing_fp=all(x['counts']['selected']['fp']<=x['counts']['raw']['fp'] for x in shards),scope='Previously inspected RGB groups; exploratory, not independent confirmation.')
