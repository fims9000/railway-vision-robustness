"""One source-separated calibration of explicit temporal conjunctions."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from adaptive_object_tnorm import METHODS,BASES,GRID
from temporal_features_fuzzy import GRID as RAW_GRID
from temporal_fuzzy_plan import TUNE,EVAL
from run_object_window_adaptive_v2 import METRO_TUNE,METRO_EVAL,MOT,METRO_PLAN_SHA
from run_remaining_groups import LARGE_SHA
from support_shards import atomic,digest

FIT={('freight',g) for g in TUNE}|{('metro',g) for g in METRO_TUNE}
CHALLENGE={('freight',g) for g in EVAL}|{('metro',g) for g in METRO_EVAL}|{('mot17',g) for g in MOT}
def read_rows(root,refs):
    ref={}
    for p in refs.glob('**/result.json'):
        r=json.loads(p.read_text())
        d='metro' if r.get('status')=='COMPLETE_SAMPLE' else ('freight' if r['dataset']=='mrsi' else r['dataset'])
        ref[d,r['group']]=r
    out={}
    for p in root.glob('**/adaptive-v2-window.json'):
        r=json.loads(p.read_text());key=(r['dataset'],r['group'])
        assert key not in out and key in ref
        o=ref[key];assert r['status']=='COMPLETE' and r['frozen_verified'] and r['weights_sha']==LARGE_SHA
        assert r['reference_sha']==digest(o) and r['raw_grid']==list(RAW_GRID) and r['grid']==list(GRID) and r['bases']==list(BASES)
        q=dict(raw=[Counter() for _ in RAW_GRID],
            curves={m:{str(b):[Counter() for _ in GRID] for b in BASES} for m in METHODS},
            diagnostics=Counter(),timing=Counter(),sha=digest(r))
        if key[0]=='metro':
            assert r['plan_sha']==o['plan_sha']==METRO_PLAN_SHA
            assert r['selected']==o['selected']
            old=[x for w in o['windows'] for x in w['rows']]
            assert [(x['id'],x['index'],x['label_sha']) for x in r['checked']]==[(x['id'],x['index'],x['label_sha']) for x in old]
            ids=[v['id'] for v in r['checked']];scored=[v['id'] for c in r['clips'] for v in c['identity']]
            assert len(scored)==len(set(scored)) and set(scored).isdisjoint(r['excluded']) and set(scored)|set(r['excluded'])==set(ids)
            q['selected']=len(ids);q['excluded']=len(r['excluded'])
        else:
            assert len(r['clips'])==len(o['clips']) and r['role']==o['role']
            for c,v in zip(r['clips'],o['clips']):
                assert c['raw_replay_exact'] and c['identity']==v['identity']
                assert all(x=={k:y[k] for k in x} for x,y in zip(c['raw_curve'],v['curves']['raw']))
            q['selected']=sum(c['frames'] for c in r['clips']);q['excluded']=0
        for c in r['clips']:
            assert c['identity_sha']==digest(c['identity']) and c['frames']==len(c['identity'])==sum(c['segments'])
            assert set(c['curves'])==set(METHODS)
            assert len(c['raw_curve'])==len(RAW_GRID)
            for x,y in zip(q['raw'],c['raw_curve']):x.update(y)
            for m,bb in c['curves'].items():
                assert set(bb)=={str(b) for b in BASES}
                for b,rr in bb.items():
                    assert len(rr)==len(GRID)
                    for j,v in enumerate(rr):
                        assert v['tp']+v['fn']==v['gt']==c['raw_curve'][0]['gt']
                        assert v['small_tp']+v['small_fn']==v['small_gt']==c['raw_curve'][0]['small_gt']
                        assert v['frames']==c['frames'] and v['fp']>=0
                        if GRID[j]==1.01:assert v==c['raw_curve'][RAW_GRID.index(float(b))]
                        q['curves'][m][b][j].update(v)
            q['diagnostics'].update(c['diagnostics']);q['timing'].update(c['timing'])
        assert q['raw'][0]['frames']==q['selected']-q['excluded']
        out[key]=q
    return out

def named(rows):return {d+':'+g:v for (d,g),v in rows.items()}

def counts(rows,m,b,t):
    v={g:(r['raw'][RAW_GRID.index(b)] if m=='raw' else r['curves'][m][str(b)][GRID.index(t)]) for g,r in rows.items()}
    q=Counter()
    for x in v.values():q.update(x)
    return dict(base=b,threshold=t,counts=q,groups=v)

def choose(rows):
    baseline=counts(rows,'raw',.4,None)
    res={}
    for m in ('raw',*METHODS):
        options=[(b,None) for b in RAW_GRID] if m=='raw' else [(b,t) for b in BASES for t in GRID]
        eligible=[]
        for b,t in options:
            q=counts(rows,m,b,t)
            if all(x['tp']>=baseline['groups'][g]['tp'] and x['fp']<=baseline['groups'][g]['fp'] for g,x in q['groups'].items()):
                eligible.append(q)
        assert eligible
        res[m]=max(eligible,key=lambda v:(v['counts']['tp'],-v['counts']['fp'],v['base'] or 0,v['threshold'] or 0))
    # One adaptive T-norm is selected on tune groups only; the mean-ranked
    # adaptive variants remain explicit controls for query-schedule effects.
    cand=max(('adaptive_min','adaptive_product'),
        key=lambda m:(res[m]['counts']['tp'],-res[m]['counts']['fp'],m=='adaptive_product'))
    b=res['raw']['counts'];x=res[cand]['counts']
    controls=[res[m]['counts'] for m in (
        'crop_only','mean_crop_only','mean_shared','mean_full','minimum','product',
        'adaptive_min_mean','adaptive_product_mean')]
    coverage=all(v['selected']>0 and v['selected']-v['excluded']>=math.ceil(.75*v['selected']) for v in rows.values())
    gate=dict(data_coverage=coverage,positive_gain=x['tp']>b['tp'],no_fp_increase=x['fp']<=b['fp'],
        ten_percent_fn_reduction=x['fn']<=.9*b['fn'] and b['fn']>0,
        beats_controls=all(x['tp']>=y['tp'] and x['fp']<=y['fp'] and (x['tp']>y['tp'] or x['fp']<y['fp']) for y in controls))
    return dict(candidate=cand,policy=res,gate=gate,eligible=all(gate.values()),tune_shas={g:v['sha'] for g,v in rows.items()})

def domain(rows,policy):
    r={m:counts(rows,m,v['base'],v['threshold']) for m,v in policy.items()}
    r['raw_fixed40']=counts(rows,'raw',.4,None)
    for tag in ('diagnostics','timing'):
        q=Counter()
        for v in rows.values():q.update(v[tag])
        r[tag]=q
    r['coverage']={g:dict(selected=v['selected'],excluded=v['excluded']) for g,v in rows.items()}
    # Retrospective grid only, never used to change the frozen policy.
    cap=r['raw_fixed40']['counts']['fp'];r['matched_fp_diagnostic']={}
    for m in ('raw',*METHODS):
        opt=[(b,None) for b in RAW_GRID] if m=='raw' else [(b,t) for b in BASES for t in GRID]
        v=[counts(rows,m,b,t) for b,t in opt];v=[x for x in v if x['counts']['fp']<=cap]
        r['matched_fp_diagnostic'][m]=max(v,key=lambda x:(x['counts']['tp'],-x['counts']['fp'],x['base'],x['threshold'] or 0)) if v else None
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('calibrate','summary'),required=True)
    for k in ('runs','refs','output','policy'):p.add_argument('--'+k,type=Path)
    a=p.parse_args();rows=read_rows(a.runs,a.refs)
    if a.mode=='calibrate':
        assert set(rows)==FIT
        out=choose(named(rows));atomic(a.output,out)
        print('WINDOW_CALIBRATION',json.dumps(dict(candidate=out['candidate'],gate=out['gate'],eligible=out['eligible'],
            counts={m:v['counts'] for m,v in out['policy'].items()})),flush=True);return
    assert set(rows)==FIT|CHALLENGE
    q=json.loads(a.policy.read_text());assert q==choose(named({k:v for k,v in rows.items() if k in FIT}))
    out=dict(status='COMPLETE',policy_sha=digest(q),calibration=q,
        domains={d:domain(named({k:v for k,v in rows.items() if k in CHALLENGE and k[0]==d}),q['policy']) for d in ('freight','metro','mot17')},
        scope='Development transfer on previously inspected source groups. Matched-FP is retrospective only; not independent final validation.')
    atomic(a.output,out)
    print('WINDOW_SUMMARY',json.dumps({d:{m:v['counts'] for m,v in r.items() if isinstance(v,dict) and 'counts' in v} for d,r in out['domains'].items()}),flush=True)
if __name__=='__main__':main()
