"""Locked groupwise selection and aggregate evaluation; no test threshold search."""
import numpy as np
from roi_verifier import FIT,TUNE,TEST,STRESS,MODES,GRID
from support_shards import digest

def choose_calibration(shards,model_sha):
    assert tuple(s['identity']['group'] for s in shards)==TUNE
    assert all(s['status']=='COMPLETE' and s['identity']['role']=='tune' and s['identity']['trained_sha']==model_sha for s in shards)
    base=np.array([[s['counts']['raw']['tp'],s['counts']['raw']['fp']] for s in shards],int)
    assert all(sum(s['gt'] for s in shards if s['identity']['group'].startswith(d+':'))>0 for d in ('F','M'))
    result={}
    for m in MODES:
        a=np.array([s['grid'][m] for s in shards],int)
        ok=(a[:,:,1]<=base[:,1,None]).all(0)
        sums=a.sum(0)
        i=max(np.flatnonzero(ok),key=lambda j:(sums[j,0],-sums[j,1],GRID[j]))
        eligible=(a[:,i,0]>=base[:,0]).all() and sums[i,0]>base[:,0].sum()
        result[m]=dict(threshold=GRID[i],tp=int(sums[i,0]),fp=int(sums[i,1]),eligible=bool(eligible),per_group=[dict(group=g,tp=int(a[k,i,0]),fp=int(a[k,i,1]),base_tp=int(base[k,0]),cap=int(base[k,1])) for k,g in enumerate(TUNE)])
    valid=[m for m in MODES if result[m]['eligible']]
    chosen=max(valid,key=lambda m:(result[m]['tp'],-result[m]['fp'],-MODES.index(m))) if valid else 'raw'
    return dict(selected=chosen,modes=result,raw_tp=int(base[:,0].sum()),raw_fp=int(base[:,1].sum()),trained_sha=model_sha,grid=list(GRID),groups=list(TUNE))

def summarize(shards,cal,groups):
    assert tuple(s['identity']['group'] for s in shards)==groups
    assert all(s['status']=='COMPLETE' and s['identity']['calibration_sha']==digest(cal) and s['identity']['trained_sha']==cal['trained_sha'] for s in shards)
    totals={};per=[]
    for s in shards:
        for m,v in sorted(s['counts'].items()):
            per.append(dict(group=s['identity']['group'],method=m,**v))
            t=totals.setdefault(m,dict(tp=0,fp=0,fn=0,gt=0,frames=0))
            for k,val in v.items():t[k]+=val
    a,b=totals['raw'],totals['selected']
    gain=[s['identity']['group'] for s in shards if s['counts']['selected']['tp']>s['counts']['raw']['tp'] and s['counts']['selected']['fp']<=s['counts']['raw']['fp']]
    return dict(calibration=cal,totals=totals,per_group=per,gain_groups=gain,delta_tp=b['tp']-a['tp'],delta_fp=b['fp']-a['fp'],scope='Previously inspected RGB groups; exploratory. IR is separate sensor stress, not independent RGB confirmation.')
