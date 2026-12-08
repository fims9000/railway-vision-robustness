"""Architecture comparison with fixed groupwise calibration and honest
retrospective FP-budget curves. Previously inspected groups are exploratory.
"""
import numpy as np
from architecture_screen import METHODS,GRID,TUNE,TEST,STRESS
from support_shards import digest

def choose(shards,training_sha):
    assert tuple(s['identity']['group'] for s in shards)==TUNE
    assert all(s['status']=='COMPLETE' and s['identity']['stage']=='tune' and s['identity']['training_sha']==training_sha for s in shards)
    assert all(sum(s['gt'] for s in shards if s['identity']['group'].startswith(d+':'))>0 for d in ('F','M'))
    base=np.array([[s['raw25']['tp'],s['raw25']['fp']] for s in shards],int)
    models={}
    for m in METHODS:
        a=np.array([s['grid'][m] for s in shards],int);total=a.sum(0)
        fp_ok=(a[:,:,1]<=base[:,1,None]).all(0)
        keep=(a[:,:,0]>=base[:,0,None]).all(0)&fp_ok
        # First search all fully feasible operating points. If none preserve
        # per-group TP, report the best FP-feasible point as a rejected control.
        pool=np.flatnonzero(keep)
        if not len(pool):pool=np.flatnonzero(fp_ok)
        if not len(pool):
            # Old frozen paired control cannot be disabled by this grid.
            models[m]=dict(threshold=None,tp=int(total[0,0]),fp=int(total[0,1]),eligible=False,fp_feasible=False,
              per_group=[dict(group=g,tp=int(a[k,0,0]),fp=int(a[k,0,1]),base_tp=int(base[k,0]),base_fp=int(base[k,1])) for k,g in enumerate(TUNE)])
            continue
        j=max(pool,key=lambda k:(total[k,0],-total[k,1],GRID[k]))
        eligible=bool(keep[j] and total[j,0]>base[:,0].sum())
        models[m]=dict(threshold=float(GRID[j]) if m!='old_shared' else None,tp=int(total[j,0]),fp=int(total[j,1]),eligible=eligible,fp_feasible=True,
          per_group=[dict(group=g,tp=int(a[k,j,0]),fp=int(a[k,j,1]),base_tp=int(base[k,0]),base_fp=int(base[k,1])) for k,g in enumerate(TUNE)])
    valid=[m for m in METHODS if models[m]['eligible']]
    selected=max(valid,key=lambda m:(models[m]['tp'],-models[m]['fp'],-METHODS.index(m))) if valid else 'raw25'
    return dict(training_sha=training_sha,selected=selected,methods=models,grid=list(GRID),groups=list(TUNE),
        baseline_tp=int(base[:,0].sum()),baseline_fp=int(base[:,1].sum()),
        shard_sha=[digest(dict(identity=s['identity'],ids=s['ids'],done=s['done'],grid=s['grid'])) for s in shards])

def sum_counters(rows):
    a={}
    for row in rows:
        for k,v in row.items():a[k]=a.get(k,0)+v
    return a

def counts(tp,fp,gt,frames):
    return dict(tp=int(tp),fp=int(fp),fn=int(gt-tp),gt=int(gt),frames=int(frames))

def summarize(shards,policy,groups):
    assert tuple(s['identity']['group'] for s in shards)==groups
    assert all(s['status']=='COMPLETE' and s['identity']['calibration_sha']==digest(policy) and s['identity']['training_sha']==policy['training_sha'] for s in shards)
    total={};per=[];diag={};matched=[];gt=sum(s['gt'] for s in shards);frames=sum(s['frames'] for s in shards)
    for s in shards:
        per.extend(dict(group=s['identity']['group'],method=m,**v) for m,v in s['counts'].items())
    for m in shards[0]['counts']:
        total[m]=sum_counters(s['counts'][m] for s in shards)
    for m in shards[0]['diagnostics']:
        diag[m]=sum_counters(s['diagnostics'][m] for s in shards)
    cap=total['raw25']['fp']
    for m in METHODS:
        a=sum((np.asarray(s['grid'][m],int) for s in shards),np.zeros((len(GRID),2),int))
        feasible=np.flatnonzero(a[:,1]<=cap)
        if len(feasible):
            k=max(feasible,key=lambda i:(a[i,0],-a[i,1],GRID[i]))
            matched.append(dict(method=m,threshold=GRID[k] if m!='old_shared' else None,cap=cap,**counts(a[k,0],a[k,1],gt,frames)))
        else:matched.append(dict(method=m,cap=cap,status='NO_FEASIBLE_POINT'))
    base=total['raw25'];selected=total['selected']
    gain=[s['identity']['group'] for s in shards if s['counts']['selected']['tp']>s['counts']['raw25']['tp'] and s['counts']['selected']['fp']<=s['counts']['raw25']['fp']]
    criteria=dict(recall_pp=(selected['tp']-base['tp'])/gt if gt else None,fn_reduction=(base['fn']-selected['fn'])/base['fn'] if base['fn'] else None,fp_increase=(selected['fp']-base['fp'])/base['fp'] if base['fp'] else None)
    f1=lambda a:2*a['tp']/max(1,2*a['tp']+a['fp']+a['fn'])
    criteria['delta_f1']=f1(selected)-f1(base)
    return dict(policy=policy,totals=total,per_group=per,diagnostics=diag,retrospective_matched_fp_grid=matched,baseline_cap=cap,
        gain_groups=gain,criteria=criteria,timing=sum_counters(s['timing'] for s in shards),
        scope='Previously inspected MRSI RGB groups: exploratory comparison. IR is a separate sensor stress test. Matched-FP grid is retrospective and never a deployable threshold.')
