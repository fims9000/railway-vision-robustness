"""Independent aggregate of the fixed external shard counts."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--shards',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    plan=json.loads(a.plan.read_text());rows={}
    for f in a.shards.glob('**/result.json'):
        x=json.loads(f.read_text());assert x['status']=='COMPLETE'
        i=x['shard'];assert x['plan_sha']==digest(plan) and x['ids']==x['done']==plan['shards'][i]['ids']
        if i in rows:assert digest(rows[i])==digest(x)
        rows[i]=x
    assert set(rows)==set(range(len(plan['shards']))),'incomplete external shards'
    groups={};totals={};ids=set()
    for i,r in sorted(rows.items()):
        assert not ids.intersection(r['ids']);ids.update(r['ids'])
        for g,ms in r['groups'].items():
            assert set(ms)==set(r['thresholds'])
            for m,v in ms.items():
                assert v['tp']+v['fn']==v['gt'] and v['fp']==v['duplicate']+v['localization']+v['background']
                groups.setdefault(g,{}).setdefault(m,Counter()).update(v)
                totals.setdefault(m,Counter()).update(v)
    assert len(ids)==plan['frames']
    assert all(v['frames']==plan['frames'] and v['gt']==plan['gt'] for v in totals.values())
    assert set(groups)==set(plan['groups'])
    for g,ms in groups.items():assert all(v['frames']==plan['groups'][g] for v in ms.values())
    guards={m:[g for g,v in groups.items() if v[m]['tp']<v['raw25']['tp'] or v[m]['fp']>v['raw25']['fp']] for m in totals}
    out=dict(status='COMPLETE',plan=plan,plan_sha=digest(plan),totals=totals,per_group=groups,guard_violations=guards,
        scope='Fixed MRSI-trained detector transfer; no external tuning; not official COCO leaderboard AP.')
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('RAILBENCH_SUMMARY',json.dumps({m:[v['tp'],v['fp'],v['fn']] for m,v in totals.items()}),flush=True)
if __name__=='__main__':main()
