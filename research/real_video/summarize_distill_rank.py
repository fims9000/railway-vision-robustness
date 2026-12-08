"""Dependency-free independent aggregate and artifact identity checks."""
import argparse, hashlib, json
from pathlib import Path

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def add(dst,v):
    for k,n in v.items():dst[k]=dst.get(k,0)+n

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    runs={}
    for f in a.directory.glob('**/result.json'):
        x=json.loads(f.read_text());key=(x['fold'],x['seed'])
        assert x['status']=='COMPLETE'
        if key in runs:assert digest(runs[key])==digest(x),('conflicting retry',key)
        runs[key]=x
    expected={(f,s) for f in range(3) for s in (42,43)}
    result=dict(status='INCOMPLETE',completed=[list(k) for k in sorted(runs)],missing=[list(k) for k in sorted(expected-set(runs))],by_seed={})
    # The same immutable group inventory is selected for each seed and role.
    manifests={}
    for key,x in runs.items():
        assert key in expected and digest(x['calibration'])==x['calibration_sha']
        roles=x['roles'];sets=[set(roles[k]) for k in ('fit','tune','evaluation')]
        assert sum(map(len,sets))==len(set.union(*sets))
        assert set(x['evaluation'])==sets[2]
        for role,gs in x['manifests'].items():
            assert set(gs)==set(roles[role])
            for g,v in gs.items():
                assert set(v['selected'])==set(v['done']) and len(v['selected'])==len(set(v['selected']))
                assert v['frames']==sum(k=='scored' for k in v['done'].values())
                if g in manifests:assert v==manifests[g],('group data mismatch',g,key)
                manifests[g]=v
        for g,v in x['evaluation'].items():
            assert v['frames']==manifests[g]['frames'] and v['gt']==manifests[g]['gt']
            for m,q in x['calibration']['methods'].items():
                for suf,k in [('', 'threshold'),('_pooled','pooled_threshold')]:
                    c=v['fixed'][m+suf]
                    assert [c['tp'],c['fp']]==v['grid'][m][x['calibration']['grid'].index(q[k])]
                    assert c['tp']+c['fn']==v['gt'] and c['fp']==c['duplicate']+c['localization']+c['background']
    for seed in (42,43):
        groups={};total={};policies={};matched={}
        for (f,s),x in sorted(runs.items()):
            if s!=seed:continue
            policies[str(f)]=x['calibration']
            for g,v in x['evaluation'].items():
                assert g not in groups
                groups[g]=v
                for m,c in v['fixed'].items():add(total.setdefault(m,{}),c)
                # Retrospective per-fold matched FP budgets are diagnostic.
            cap=sum(v['fixed']['raw25']['fp'] for v in x['evaluation'].values())
            g0=next(iter(x['evaluation'].values()))
            for m in g0['grid']:
                arr=[[sum(v['grid'][m][i][j] for v in x['evaluation'].values()) for j in (0,1)] for i in range(len(x['calibration']['grid']))]
                i=max((i for i,v in enumerate(arr) if v[1]<=cap),key=lambda i:(arr[i][0],-arr[i][1],x['calibration']['grid'][i]))
                matched.setdefault(m,[]).append(dict(fold=f,tp=arr[i][0],fp=arr[i][1],cap=cap,threshold=x['calibration']['grid'][i]))
        guard={}
        for m in total:
            if m=='raw25':continue
            guard[m]=[g for g,v in groups.items() if v['fixed'][m]['tp']<v['fixed']['raw25']['tp'] or v['fixed'][m]['fp']>v['fixed']['raw25']['fp']]
        result['by_seed'][str(seed)]=dict(totals=total,per_group=groups,policies=policies,guard_violations=guard,retrospective_per_fold=matched)
    if set(runs)==expected:
        assert all(len(v['per_group'])==11 for v in result['by_seed'].values())
        result['status']='COMPLETE'
    result['scope']='Development-only, seeds separately; no previous TEST or IR; no independent-source claim.'
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('M8_SUMMARY',result['status'],result['completed'],flush=True)
    for seed,v in result['by_seed'].items():
        print(seed,{m:[c['tp'],c['fp'],c['fn']] for m,c in v['totals'].items()},flush=True)
    assert result['status']=='COMPLETE','not all prospectively specified folds/seeds complete'

if __name__=='__main__':main()
