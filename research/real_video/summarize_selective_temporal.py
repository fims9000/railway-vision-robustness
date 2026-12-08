"""One locked development gate, not a search over new architectures."""
import argparse,json
from collections import Counter
from pathlib import Path
from selective_temporal import METHODS,PROTECT,GEOMETRY
from temporal_features_fuzzy import GRID
from temporal_fuzzy_plan import TUNE,EVAL
from run_temporal_fuzzy import MOT17,MOT20
from run_remaining_groups import LARGE_SHA
from support_shards import atomic,digest

CANDIDATE='selective_product'
def counts(groups):
    out={m:[Counter() for _ in GRID] for m in METHODS}
    for v in groups.values():
        for m in METHODS:
            for a,b in zip(out[m],v[m]):a.update(b)
    return out

def choose(groups):
    all_counts=counts(groups);j0=GRID.index(.4)
    bases={g:v['raw'][j0] for g,v in groups.items()}
    policy={}
    for m in METHODS:
        v=all_counts[m]
        fp=[j for j in range(len(GRID)) if all(a[m][j]['fp']<=bases[g]['fp'] for g,a in groups.items())]
        ok=[j for j in fp if all(a[m][j]['tp']>=bases[g]['tp'] for g,a in groups.items())]
        order=lambda j:(v[j]['tp'],-v[j]['fp'],GRID[j])
        j=max(ok or fp,key=order)
        policy[m]=dict(threshold=GRID[j],eligible=bool(ok),counts=v[j],groups={g:a[m][j] for g,a in groups.items()})
    return policy

def gate(policy):
    c=policy[CANDIDATE];raw=policy['raw']['counts']
    if not c['eligible']:return False,'per-group TP/FP guard failed'
    if c['counts']['tp']<=raw['tp']:return False,'no extra true detections vs calibrated raw'
    for m,p in policy.items():
        if m==CANDIDATE or not p['eligible']:continue
        a=c['counts'];b=p['counts']
        if a['tp']<b['tp'] or a['fp']>b['fp'] or (a['tp']==b['tp'] and a['fp']==b['fp']):
            return False,'no Pareto improvement vs '+m
    return True,'strict development gate passed'

def read_rows(directory,refs):
    rows={}
    original={}
    for f in refs.glob('**/result.json'):
        r=json.loads(f.read_text());key=(r['dataset'],r['group'])
        assert key not in original;original[key]=r
    for f in directory.glob('**/result.json'):
        r=json.loads(f.read_text());key=(r['dataset'],r['group'])
        assert key not in rows and key in original
        old=original[key]
        assert r['status']=='COMPLETE' and r['frozen_verified'] and r['reference_sha']==digest(old)
        assert r['weights_sha']==old['weights_sha']==LARGE_SHA and r['grid']==list(GRID)
        assert r['protect']==PROTECT and r['geometry']==GEOMETRY and r['role']==old['role']
        assert len(r['clips'])==len(old['clips'])
        # Do not silently drop nonexact groups; preserve difference and reject gate.
        for c,o in zip(r['clips'],old['clips']):
            assert c['identity_sha']==digest(o['identity']) and c['frames']==o['frames'] and c['contexts']==o['contexts']
            assert set(c['curves'])==set(METHODS)
            for m,rr in c['curves'].items():
                assert len(rr)==len(GRID)
                for j,q in enumerate(rr):
                    base=c['curves']['raw'][j]
                    assert q['frames']==c['frames'] and q['gt']==base['gt']==q['tp']+q['fn']
                    assert q['small_gt']==base['small_gt']==q['small_tp']+q['small_fn']
                    assert q['fp']>=0
                    if m in ('raw','product','cosine') and c['replay_exact']:
                        assert q==o['curves'][m][j]
        curves={m:[Counter() for _ in GRID] for m in METHODS}
        for c in r['clips']:
            for m in METHODS:
                for a,b in zip(curves[m],c['curves'][m]):a.update(b)
        rows[key]=(r,curves)
    return rows

def dataset_report(groups,policy):
    tt=counts(groups);out={}
    for m in METHODS:
        out[m]={}
        for tag,t in [('fixed40',.4),('locked',policy[m]['threshold'])]:
            j=GRID.index(t)
            out[m][tag]=dict(threshold=t,counts=tt[m][j],groups={g:v[m][j] for g,v in groups.items()})
        cap=tt['raw'][GRID.index(.4)]['fp']
        j=max((j for j,v in enumerate(tt[m]) if v['fp']<=cap),key=lambda j:(tt[m][j]['tp'],-tt[m][j]['fp'],GRID[j]))
        out[m]['retrospective_matched_fp']=dict(threshold=GRID[j],counts=tt[m][j],cap=cap)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('calibrate','summary','pilot'),required=True)
    for k in ('runs','refs','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--policy',type=Path);a=p.parse_args();rows=read_rows(a.runs,a.refs)
    fit={('mrsi',g) for g in TUNE}
    if a.mode=='pilot':
        assert set(rows)=={('mot17','02'),('mot17','09'),('mot17','10')}
        groups={g:v for (_,g),(r,v) in rows.items()}
        pol={m:{'threshold':.4} for m in METHODS}
        out=dict(status='COMPLETE',scope='Mechanism-only previously observed pilot; no threshold selection',
            replay_exact=all(r['exact_metric_replay'] for r,v in rows.values()),results=dataset_report(groups,pol))
        atomic(a.output,out);print('SELECTIVE_PILOT',json.dumps(out),flush=True);return
    if a.mode=='calibrate':
        assert set(rows)==fit
        groups={g:v for (_,g),(r,v) in rows.items()}
        pol=choose(groups);eligible,why=gate(pol)
        exact=all(r['exact_metric_replay'] for r,v in rows.values())
        if not exact:eligible=False;why='original control metrics do not replay exactly'
        out=dict(status='COMPLETE',candidate=CANDIDATE,weights_sha=LARGE_SHA,
            calibration_sha=digest({g:rows['mrsi',g][0] for g in TUNE}),
            eligible=eligible,reason=why,policy=pol,replay_exact=exact,
            fixed40={m:counts(groups)[m][GRID.index(.4)] for m in METHODS})
        atomic(a.output,out);print('SELECTIVE_GATE',json.dumps(out),flush=True);return
    expected=fit|{('mrsi',g) for g in EVAL}|{('mot17',g) for g in MOT17}|{('mot20',g) for g in MOT20}
    assert set(rows)==expected
    pol=json.loads(a.policy.read_text())
    assert pol['eligible'] and pol['candidate']==CANDIDATE
    assert pol['calibration_sha']==digest({g:rows['mrsi',g][0] for g in TUNE})
    assert pol['policy']==choose({g:rows['mrsi',g][1] for g in TUNE})
    assert gate(pol['policy'])[0]
    groups={d:{g:v for (dd,g),(r,v) in rows.items() if dd==d and (d!='mrsi' or g in EVAL)} for d in ('mrsi','mot17','mot20')}
    out=dict(status='COMPLETE',policy_sha=digest(pol),replay_exact=all(r['exact_metric_replay'] for r,v in rows.values()),
        datasets={d:dataset_report(v,pol['policy']) for d,v in groups.items()},
        scope='Previously inspected development scenes only; no independent confirmatory claim.')
    atomic(a.output,out);print('SELECTIVE_SUMMARY',json.dumps(out),flush=True)
if __name__=='__main__':main()
