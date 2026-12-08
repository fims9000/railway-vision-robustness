"""Aggregate completed diagnostic shards and verify frozen fixed counts."""
import argparse,json,hashlib
from pathlib import Path

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def merge(a,b):
    for k,v in b.items():
        if isinstance(v,dict):merge(a.setdefault(k,{}),v)
        else:a[k]=a.get(k,0)+v
    return a
def main():
    p=argparse.ArgumentParser()
    for k in ('plan','shards','reference','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['plan_sha']==digest(plan)
    shards={}
    for path in a.shards.glob('**/diagnostic.json'):
        x=json.loads(path.read_text());i=x['shard']
        assert i not in shards and x['status']=='COMPLETE' and x['plan_sha']==digest(plan)
        assert x['done']==x['ids']==plan['shards'][i]['ids']
        shards[i]=x
    assert set(shards)==set(range(len(plan['shards'])))
    groups={};fixed={}
    for x in shards.values():
        merge(groups,x['groups']);merge(fixed,x['fixed'])
    assert fixed==ref['per_group']
    total={}
    for g,v in groups.items():
        assert set(v)==set(ref['totals'])|{'M6_uncorrected_pooled','M7_uncorrected_pooled'}
        for m,c in v.items():
            assert c['frames']==plan['groups'][g]
            assert sum(c['losses'].values())==c['gt']-c['capacity']['fixed']
            assert sum(x['gt'] for x in c['size_coverage'].values())==c['gt']
            if m in fixed[g]:assert c['capacity']['fixed']==fixed[g][m]['tp']
            merge(total.setdefault(m,{}),c)
    assert all(v['frames']==plan['frames'] and v['gt']==plan['gt'] for v in total.values())
    assert all(v['capacity']['fixed']==ref['totals'][m]['tp'] for m,v in total.items() if m in ref['totals'])
    out=dict(status='COMPLETE',plan_sha=digest(plan),frames=plan['frames'],gt=plan['gt'],totals=total,per_group=groups,fixed_metrics_reproduced=True,scope='Exploratory error decomposition of existing external cohort. No new test or threshold selection.')
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('DENSE_EXTERNAL_SUMMARY',json.dumps({m:{'capacity':v['capacity'],'losses':v['losses']} for m,v in total.items()}),flush=True)
if __name__=='__main__':main()
