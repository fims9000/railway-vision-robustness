"""Freeze a railway-only calibration and audit every held-out/transfer scene."""
import argparse,json
from collections import Counter
from pathlib import Path
from support_shards import atomic,digest
from temporal_features_fuzzy import GRID,METHODS
from temporal_fuzzy_plan import TUNE,EVAL
from run_temporal_fuzzy import MOT17,MOT20
from run_remaining_groups import LARGE_SHA

def read_all(path,plan):
    rows={}
    for f in path.glob('**/result.json'):
        r=json.loads(f.read_text());key=(r['dataset'],r['group'])
        assert key not in rows and r['status']=='COMPLETE' and r['frozen_verified'] and r['weights_sha']==LARGE_SHA and r['grid']==list(GRID)
        assert r['role']==('tune' if key[0]=='mrsi' and key[1] in TUNE else 'challenge')
        ids=[]
        for c in r['clips']:
            assert len(c['identity'])==c['frames'] and c['contexts']<=c['frames']-1
            ids.extend(v['id'] for v in c['identity'])
            assert set(c['curves'])==set(METHODS)
            for m,grid in c['curves'].items():
                assert len(grid)==len(GRID)
                for j,q in enumerate(grid):
                    b=c['curves']['raw'][j]
                    assert q['frames']==c['frames'] and q['gt']==b['gt']==q['tp']+q['fn']
                    assert q['small_gt']==b['small_gt']==q['small_tp']+q['small_fn']
                    assert q['tp']<=q['gt'] and q['small_tp']<=q['tp']
                    assert q['fp']>=0
                    if key[0]!='mrsi':
                        assert q['adjacent_gt']==b['adjacent_gt']
                        assert q['adjacent_both']+q['adjacent_loss']+q['adjacent_recovery']<=q['adjacent_gt']
        assert len(ids)==len(set(ids))
        if key[0]=='mrsi':
            assert r['plan_sha']==digest(plan)
            exp=plan['groups'][key[1]]
            assert ids==[i for c in exp['clips'] for i in c['ids']] and len(ids)==exp['frames']
        else:
            assert len(ids)==(96 if key[0]=='mot17' else 48)
        rows[key]=r
    return rows

def curves(r):
    a={m:[Counter() for _ in GRID] for m in METHODS}
    for c in r['clips']:
        for m in METHODS:
            for x,y in zip(a[m],c['curves'][m]):x.update(y)
    return a

def totals(groups):
    a={m:[Counter() for _ in GRID] for m in METHODS}
    for g in groups.values():
        for m in METHODS:
            for x,y in zip(a[m],g[m]):x.update(y)
    return a

def policy(groups):
    base={g:v['raw'][GRID.index(.4)] for g,v in groups.items()}
    tt=totals(groups);out={}
    assert sum(v['gt'] for v in base.values())>0
    for m in METHODS:
        v=tt[m]
        fp=[j for j in range(len(GRID)) if all(q[m][j]['fp']<=base[g]['fp'] for g,q in groups.items())]
        ok=[j for j in fp if all(q[m][j]['tp']>=base[g]['tp'] for g,q in groups.items())]
        order=lambda j:(v[j]['tp'],-v[j]['fp'],GRID[j])
        j=max(ok or fp,key=order);k=max((i for i,x in enumerate(v) if x['fp']<=sum(b['fp'] for b in base.values())),key=order)
        out[m]=dict(strict=dict(threshold=GRID[j],eligible=bool(ok),tune=v[j]),pooled=dict(threshold=GRID[k],tune=v[k]))
    return out

def report(groups,pol):
    t=totals(groups);out={}
    for m in METHODS:
        out[m]={}
        for name,th in [('fixed40',.4),('strict',pol[m]['strict']['threshold']),('pooled',pol[m]['pooled']['threshold'])]:
            j=GRID.index(th);out[m][name]=dict(threshold=th,counts=t[m][j],per_group={g:v[m][j] for g,v in groups.items()},
                violations=[g for g,v in groups.items() if v[m][j]['fp']>v['raw'][GRID.index(.4)]['fp'] or v[m][j]['tp']<v['raw'][GRID.index(.4)]['tp']])
        cap=t['raw'][GRID.index(.4)]['fp'];j=max((j for j,x in enumerate(t[m]) if x['fp']<=cap),key=lambda j:(t[m][j]['tp'],-t[m][j]['fp'],GRID[j]))
        out[m]['retrospective_matched_fp']=dict(threshold=GRID[j],cap=cap,counts=t[m][j])
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('calibrate','summary'),required=True)
    for k in ('plan','runs','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--policy',type=Path);a=p.parse_args()
    plan=json.loads(a.plan.read_text());rows=read_all(a.runs,plan)
    fit={('mrsi',g) for g in TUNE}
    if a.mode=='calibrate':
        assert set(rows)==fit
        groups={g:curves(r) for (_,g),r in rows.items()}
        pol=dict(plan_sha=digest(plan),weights_sha=LARGE_SHA,grid=GRID,policy=policy(groups),tune_sha=digest({g:rows['mrsi',g] for g in TUNE}))
        atomic(a.output,pol);print('TEMPORAL_POLICY',json.dumps(pol['policy']),flush=True);return
    expected=fit|{('mrsi',g) for g in EVAL}|{('mot17',g) for g in MOT17}|{('mot20',g) for g in MOT20}
    assert set(rows)==expected
    pol=json.loads(a.policy.read_text())
    assert pol['plan_sha']==digest(plan) and pol['weights_sha']==LARGE_SHA and pol['grid']==list(GRID)
    assert pol['tune_sha']==digest({g:rows['mrsi',g] for g in TUNE})
    assert pol['policy']==policy({g:curves(rows['mrsi',g]) for g in TUNE})
    assert len({rows['mot20',g]['source_revision'] for g in MOT20})==1
    groups={d:{g:curves(r) for (dd,g),r in rows.items() if dd==d and (d!='mrsi' or g in EVAL)} for d in ('mrsi','mot17','mot20')}
    z={d:report(gs,pol['policy']) for d,gs in groups.items()}
    timing={};gate={}
    for (d,g),r in rows.items():
        for c in r['clips']:
            timing.setdefault(d,Counter()).update(c['timing'])
            for m,v in c['gate_stats'].items():gate.setdefault(d,{}).setdefault(m,Counter()).update(v)
    out=dict(status='COMPLETE',plan_sha=digest(plan),policy_sha=digest(pol),policy=pol['policy'],datasets=z,timing=timing,gate_stats=gate,
        scope='Exploratory previously observed groups. No new independent final validation; exact counts conditional on available annotations.')
    atomic(a.output,out)
    print('TEMPORAL_SUMMARY',json.dumps({d:{m:{k:x['counts'] for k,x in q.items()} for m,q in ms.items()} for d,ms in z.items()}),flush=True)
if __name__=='__main__':main()
