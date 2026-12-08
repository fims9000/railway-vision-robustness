"""Train only on locked fit groups; calibrate on distinct tune groups.

Report previously examined challenge as development evidence only. No choice
or threshold fitting on challenge rows. Model has no geometry changes.
"""
import argparse,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

GRID=(0.,.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.65,.7,.8,.9,.95,1.01)
METHODS=('raw','score_geometry','quality')
BASE_DIM=6
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def validate(r,d):
    n=len(r['score']);assert len(r['x'])==len(r['y'])==len(r['category'])==n
    assert len(r['edges'])==r['gt']
    assert all(len(x)==d and np.isfinite(x).all() for x in r['x'])
    assert all(0<=i<n for e in r['edges'] for i in e)
    assert all(p>=.01 and p<=1 for p in r['score'])
    assert set(r['y'])<={0,1} and set(r['category'])<={0,1,2}
    assert sum(r['y'])==count(r,np.ones(n,bool))['tp']

def count(r,keep):
    n=len(keep);assert n==len(r['score'])
    mask=np.flatnonzero(keep);k=len(mask)
    e=np.zeros((r['gt'],n),bool)
    for i,edge in enumerate(r['edges']):e[i,edge]=True
    if r['gt'] and k:
        tp=int((maximum_bipartite_matching(csr_matrix(e[:,mask]),perm_type='column')>=0).sum())
    else:tp=0
    c=np.asarray(r['category'],int)[mask]
    out=dict(tp=tp,fp=k-tp,fn=r['gt']-tp,duplicate=int((c==2).sum())-tp,
        localization=int((c==1).sum()),background=int((c==0).sum()),frames=1,gt=r['gt'])
    assert out['fp']==out['duplicate']+out['localization']+out['background']
    return out

def fit(rows,dim):
    # Equal weight per source and per observed class within source. No search.
    by=defaultdict(list)
    for r in rows:
        for x,y in zip(r['x'],r['y']):by[r['group']].append((x[:dim],y))
    assert by and all(v for v in by.values())
    x=[];y=[];w=[]
    for g,items in sorted(by.items()):
        c=Counter(v for _,v in items)
        for a,b in items:x.append(a);y.append(b);w.append(1/(len(by)*len(c)*c[b]))
    x=np.asarray(x,float);y=np.asarray(y,int);w=np.asarray(w,float);w*=len(w)/w.sum()
    assert set(y)=={0,1}
    scale=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=1.,max_iter=1000,solver='lbfgs',random_state=42).fit(scale.transform(x),y,sample_weight=w)
    assert model.n_iter_[0]<1000
    # Persist transparent, portable coefficient arrays.
    return dict(dim=dim,mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),
        coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
        fit_candidates=len(y),fit_positive=int(y.sum()),fit_groups=sorted(by))

def score(r,model):
    if not r['x']:return np.empty(0,float)
    from scipy.special import expit
    x=np.asarray(r['x'])[:,:model['dim']]
    return expit(((x-model['mean'])/model['scale'])@np.asarray(model['coefficients'])+model['intercept'])

def curves(rows,models):
    groups={}
    for r in rows:
        g=groups.setdefault(r['group'],{})
        for m in METHODS:
            s=np.asarray(r['score']) if m=='raw' else score(r,models[m])
            a=g.setdefault(m,[Counter() for _ in GRID])
            for i,t in enumerate(GRID):a[i].update(count(r,s>=t))
    return groups

def choose(groups):
    base={g:v['raw'][GRID.index(.4)] for g,v in groups.items()}
    policies={}
    for m in METHODS:
        totals=[Counter() for _ in GRID]
        for v in groups.values():
            for a,b in zip(totals,v[m]):a.update(b)
        fp_ok=[i for i in range(len(GRID)) if all(v[m][i]['fp']<=base[g]['fp'] for g,v in groups.items())]
        keep=[i for i in fp_ok if all(v[m][i]['tp']>=base[g]['tp'] for g,v in groups.items())]
        order=lambda i:(totals[i]['tp'],-totals[i]['fp'],GRID[i])
        j=max(keep or fp_ok,key=order)
        k=max((i for i in range(len(GRID)) if totals[i]['fp']<=sum(v['fp'] for v in base.values())),key=order)
        policies[m]=dict(strict=dict(threshold=GRID[j],eligible=bool(keep),tune=totals[j]),
                         pooled=dict(threshold=GRID[k],tune=totals[k]))
    return policies

def main():
    p=argparse.ArgumentParser()
    for k in ('plan','shards','reference','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['plan_sha']==plan['challenge_plan_sha']
    parts={};roles=defaultdict(list);features=None;weights=None
    for f in a.shards.glob('**/features.json'):
        x=json.loads(f.read_text());i=x['shard'];r=plan['shards'][i]
        assert x['status']=='COMPLETE' and x['plan_sha']==digest(plan) and i not in parts
        assert x['role']==r['role'] and x['ids']==r['ids']==[v['id'] for v in x['rows']]
        if features is None:features=x['features'];weights=x['weights_sha']
        assert features==x['features'] and weights==x['weights_sha'] and len(features)==13
        for v in x['rows']:validate(v,len(features))
        parts[i]=x;roles[x['role']].extend(x['rows'])
    assert set(parts)==set(range(len(plan['shards'])))
    all_ids=[v['id'] for rows in roles.values() for v in rows];assert len(all_ids)==len(set(all_ids))
    for role,v in roles.items():
        assert dict(frames=len(v),gt=sum(r['gt'] for r in v))==plan['roles'][role]
    groups={r:{v['group'] for v in rows} for r,rows in roles.items()}
    assert len(set.union(*groups.values()))==sum(map(len,groups.values()))
    models={'score_geometry':fit(roles['fit'],BASE_DIM),'quality':fit(roles['fit'],len(features))}
    tune=curves(roles['tune'],models);policy=choose(tune)
    # Freeze coefficients and policies before evaluating challenge.
    record=dict(plan_sha=digest(plan),features=features,weights_sha=weights,models=models,policy=policy,grid=list(GRID))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.with_name('quality_policy.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    challenge=curves(roles['challenge'],models)
    for g,v in challenge.items():
        for t in (.25,.4):
            q=v['raw'][GRID.index(t)]
            assert q==ref['per_group'][g]['larger_full1792']['fixed']['larger25' if t==.25 else 'larger40'],('old baseline mismatch',g,t)
    summary={}
    for m in METHODS:
        summary[m]={}
        for label in ('strict','pooled'):
            t=policy[m][label]['threshold'];per={g:v[m][GRID.index(t)] for g,v in challenge.items()}
            total=Counter()
            for v in per.values():total.update(v)
            summary[m][label]=dict(threshold=t,counts=total,per_group=per,
                violations=[g for g,v in per.items() if v['tp']<challenge[g]['raw'][GRID.index(.4)]['tp'] or v['fp']>challenge[g]['raw'][GRID.index(.4)]['fp']])
    out=dict(status='COMPLETE',policy_sha=digest(record),policy=record,roles=plan['roles'],tune_curves=tune,challenge_curves=challenge,
        challenge=summary,scope='Exploratory development challenge only; no independent dataset or final method claim.')
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('QUALITY_DEVELOPMENT_SUMMARY',json.dumps({m:{k:v['counts'] for k,v in a.items()} for m,a in summary.items()}),flush=True)
if __name__=='__main__':main()
