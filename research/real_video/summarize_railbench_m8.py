"""Aggregate independent source transfer without pooling repeated seed predictions."""
import argparse,json,hashlib
from collections import Counter
from pathlib import Path
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--shards',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    plan=json.loads(a.plan.read_text());expected={f'{f}:{s}' for f in range(3) for s in (42,43)}
    shards={}
    for path in a.shards.glob('**/result.json'):
        x=json.loads(path.read_text());i=x['shard']
        assert x['status']=='COMPLETE' and x['plan_sha']==digest(plan) and x['ids']==x['done']==plan['shards'][i]['ids']
        assert i not in shards and set(x['runs'])==expected
        shards[i]=x
    assert set(shards)==set(range(len(plan['shards'])))
    runs={}
    for x in shards.values():
        for key,r in x['runs'].items():
            ident={k:r[k] for k in ('fit_sha','calibration_sha','points','selected')}
            out=runs.setdefault(key,dict(identity=ident,groups={},totals={}))
            assert out['identity']==ident
            for g,ms in r['groups'].items():
                assert set(ms)==set(ident['points'])
                for m,v in ms.items():
                    assert v['tp']+v['fn']==v['gt'] and v['fp']==v['duplicate']+v['localization']+v['background']
                    out['groups'].setdefault(g,{}).setdefault(m,Counter()).update(v)
                    out['totals'].setdefault(m,Counter()).update(v)
    for key,r in runs.items():
        assert set(r['groups'])==set(plan['groups'])
        for g,ms in r['groups'].items():
            assert all(v['frames']==plan['groups'][g] for v in ms.values())
        assert all(v['frames']==plan['frames'] and v['gt']==plan['gt'] for v in r['totals'].values())
        r['guard_violations']={m:[g for g,v in r['groups'].items() if v[m]['tp']<v['raw25']['tp'] or v[m]['fp']>v['raw25']['fp']] for m in r['totals']}
    result=dict(status='COMPLETE',plan_sha=digest(plan),plan=plan,runs=runs,scope='Six separate fixed development checkpoints on the same 144 external frames. No external selection; seeds/folds are repeated predictions, not independent samples.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('M8_EXTERNAL_SUMMARY',json.dumps({k:{m:[v['tp'],v['fp'],v['fn']] for m,v in r['totals'].items()} for k,r in sorted(runs.items())}),flush=True)
if __name__=='__main__':main()
