"""Frozen neck transfer: shared backbone, simple frame-conditioned thresholds.
No labels at inference. The two detector branches preserve their own necks.
"""
import numpy as np,torch,cv2
from scipy.special import expit
from dual_head import accept,single_forward
from architecture_screen import GRID,TUNE,TEST,STRESS
from run_dual_head import direct_counts
from support_shards import digest

RAW_GRID=(.15,.2,.25,.3,.4,.5,.65,1.01)
MODES=('plain','light+','light-','contrast+','contrast-')
FAMILIES=('single_pooled','single_strict','single_domain','paired_global','paired_domain','paired_context')
TRAINING_SHA='76e1898650915210e4e1f33e9928903a6f4acf4b205b2084959a13357c34eb3b'
def domain(g):return 'F' if g.startswith('F:') else 'M'

def verify_prefix(a,b):
    assert len(a.model)==len(b.model)==23 and a.save==b.save
    for i,(p,q) in enumerate(zip(a.model,b.model)):
        assert p.i==q.i==i and p.f==q.f and type(p)==type(q)
    x=a.model[:10].state_dict();y=b.model[:10].state_dict()
    assert x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x),'backbone not frozen'

def forward_layers(m,x,y,start,end):
    for layer in m.model[start:end]:
        if layer.f!=-1:
            x=y[layer.f] if isinstance(layer.f,int) else [x if j==-1 else y[j] for j in layer.f]
        x=layer(x)
        y.append(x if layer.i in m.save else None)
    return x,y

@torch.inference_mode()
def shared_neck(a,b,X):
    a.eval();b.eval()
    x,y=forward_layers(a,X,[],0,10)
    p,_=forward_layers(a,x,list(y),10,len(a.model))
    q,_=forward_layers(b,x,list(y),10,len(b.model))
    return p[0] if isinstance(p,tuple) else p,q[0] if isinstance(q,tuple) else q

def image_context(im):
    x=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA).astype(float)/255.
    z=x@np.array([.114,.587,.299])
    return float(np.clip(2*(z.mean()-.5),-1,1)),float(np.clip(4*(z.std()-.25),-1,1))

def adjusted(p,context,mode):
    q=np.asarray(p,float).reshape(-1,5).copy()
    if mode=='plain':return q
    l,c=context
    delta={'light+':l,'light-':-l,'contrast+':c,'contrast-':-c}[mode]
    s=np.clip(q[:,4],1e-6,1-1e-6)
    q[:,4]=expit(np.log(s/(1-s))+delta)
    return q

def grid_counts(gt,raw,neck,context):
    single=np.asarray([direct_counts(gt,neck[neck[:,4]>=t]) for t in GRID],int)
    pair=np.empty((len(MODES),len(RAW_GRID),len(GRID),2),int)
    for k,m in enumerate(MODES):
        q=adjusted(neck,context,m)
        for i,t in enumerate(RAW_GRID):
            for j,u in enumerate(GRID):pair[k,i,j]=direct_counts(gt,accept(raw,q,t,u))
    return single,pair

def candidate(shards,family):
    base=np.array([[s['raw25']['tp'],s['raw25']['fp']] for s in shards],int)
    s=np.array([v['single'] for v in shards],int)
    p=np.array([v['pair'] for v in shards],int)
    if family in ('single_pooled','single_strict'):
        rows=s
        pars=[dict(kind='single',threshold=t) for t in GRID]
    elif family in ('paired_global','paired_context'):
        n=len(MODES) if family=='paired_context' else 1
        rows=p[:,:n].reshape(len(shards),-1,2)
        pars=[dict(kind='paired',mode=m,raw=t,neck=u) for m in MODES[:n] for t in RAW_GRID for u in GRID]
    else:raise ValueError(family)
    total=rows.sum(0)
    fp_ok=(total[:,1]<=base[:,1].sum()) if family=='single_pooled' else (rows[:,:,1]<=base[:,1,None]).all(0)
    keep=(rows[:,:,0]>=base[:,0,None]).all(0)&(rows[:,:,1]<=base[:,1,None]).all(0)
    # Pooled is deliberately a separate, weaker calibration control.
    pool=np.flatnonzero(fp_ok if family=='single_pooled' else keep)
    if not len(pool):pool=np.flatnonzero(fp_ok)
    assert len(pool)
    j=max(pool,key=lambda k:(total[k,0],-total[k,1],-k))
    return dict(rule=pars[j],tp=int(total[j,0]),fp=int(total[j,1]),
      eligible=bool(keep[j] and (total[j,0]>base[:,0].sum() or total[j,1]<base[:,1].sum())),
      per_group=[dict(group=v['identity']['group'],tp=int(rows[i,j,0]),fp=int(rows[i,j,1]),base_tp=int(base[i,0]),base_fp=int(base[i,1])) for i,v in enumerate(shards)])

def domain_candidate(shards,single):
    a={}
    for d in ('F','M'):
        z=[v for v in shards if domain(v['identity']['group'])==d]
        assert z
        a[d]=candidate(z,'single_strict' if single else 'paired_global')
    groups=[g for v in a.values() for g in v['per_group']]
    tp=sum(v['tp'] for v in a.values());fp=sum(v['fp'] for v in a.values())
    ok=all(g['tp']>=g['base_tp'] and g['fp']<=g['base_fp'] for g in groups)
    return dict(rule=dict(kind='domain',domains={d:v['rule'] for d,v in a.items()}),tp=tp,fp=fp,
      eligible=bool(ok and (tp>sum(g['base_tp'] for g in groups) or fp<sum(g['base_fp'] for g in groups))),per_group=groups)

def calibrate(shards):
    assert tuple(s['identity']['group'] for s in shards)==TUNE
    assert all(s['identity']['role']=='tune' and s['identity']['training_sha']==TRAINING_SHA and s['status']=='COMPLETE' for s in shards)
    a={}
    for f in FAMILIES:
        a[f]=domain_candidate(shards,f=='single_domain') if f.endswith('_domain') else candidate(shards,f)
    # Explicitly exclude the pooled-only control from the guarded selection.
    valid=[f for f in FAMILIES if f!='single_pooled' and a[f]['eligible']]
    chosen=max(valid,key=lambda f:(a[f]['tp'],-a[f]['fp'],-FAMILIES.index(f))) if valid else 'raw25'
    loo=[]
    for i,s in enumerate(shards):
        z=[v for j,v in enumerate(shards) if j!=i]
        p=candidate(z,'single_pooled')
        j=GRID.index(p['rule']['threshold'])
        loo.append(dict(group=s['identity']['group'],threshold=GRID[j],tp=s['single'][j][0],fp=s['single'][j][1],raw=s['raw25']))
    return dict(training_sha=TRAINING_SHA,selected=chosen,methods=a,loo_single_pooled=loo,
        tune_groups=list(TUNE),tune_shards=[digest(dict(identity=s['identity'],ids=s['ids'],done=s['done'],single=s['single'],pair=s['pair'])) for s in shards],
        scope='Guarded selection: no TP loss and no added FP in each tuning group; pooled TP gain or FP reduction. Pooled-only control separate.')

def apply(rule,group,raw,neck,context):
    if rule['kind']=='domain':return apply(rule['domains'][domain(group)],group,raw,neck,context)
    if rule['kind']=='single':return neck[neck[:,4]>=rule['threshold']]
    if rule['kind']=='paired':return accept(raw,adjusted(neck,context,rule['mode']),rule['raw'],rule['neck'])
    raise ValueError(rule)

def audit_previous(shards):
    """Reuse exact archived grids, no new inference, thresholds from tune only."""
    from architecture_screen import GRID
    t=[s for s in shards if s['identity']['stage']=='tune'];t.sort(key=lambda s:TUNE.index(s['identity']['group']))
    assert tuple(s['identity']['group'] for s in t)==TUNE
    assert all(s['status']=='COMPLETE' and s['identity']['training_sha']==TRAINING_SHA for s in shards)
    tt=[dict(identity=dict(group=s['identity']['group']),raw25=s['raw25'],single=s['grid']['neck_head'],pair=np.zeros((len(MODES),len(RAW_GRID),len(GRID),2),int).tolist()) for s in t]
    policies={f:(domain_candidate(tt,True) if f=='single_domain' else candidate(tt,f)) for f in ('single_pooled','single_strict','single_domain')}
    out={}
    for f,v in policies.items():
        rows=[]
        for s in shards:
            g=s['identity']['group'];r=v['rule'];r=r['domains'][domain(g)] if r['kind']=='domain' else r
            tp,fp=s['grid']['neck_head'][GRID.index(r['threshold'])]
            rows.append(dict(group=g,stage=s['identity']['stage'],threshold=r['threshold'],tp=tp,fp=fp,gt=s['gt'],raw=s['raw25']))
        out[f]=dict(policy=v,rows=rows)
    return out
