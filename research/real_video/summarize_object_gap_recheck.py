"""Thresholds selected only on the four MRSI tune groups."""
import argparse,json
from collections import Counter
from pathlib import Path
from object_gap_recheck import METHODS,BASES,GRID
from temporal_features_fuzzy import GRID as RAW_GRID
from temporal_fuzzy_plan import TUNE,EVAL
from run_remaining_groups import LARGE_SHA
from support_shards import atomic,digest

def read_rows(root,refs):
    original={}
    for p in refs.glob('**/result.json'):
        r=json.loads(p.read_text());k=(r['dataset'],r['group'])
        assert k not in original;original[k]=r
    groups={}
    for p in root.glob('**/gap.json'):
        r=json.loads(p.read_text());k=(r['dataset'],r['group']);old=original[k]
        assert k not in groups and r['status']=='COMPLETE' and r['frozen_verified'] and r['raw_replay_exact']
        assert r['reference_sha']==digest(old) and r['weights_sha']==old['weights_sha']==LARGE_SHA
        assert r['grid']==list(GRID) and r['raw_grid']==list(RAW_GRID) and r['bases']==list(BASES)
        assert r['role']==old['role'] and len(r['clips'])==len(old['clips'])
        g=dict(raw=[Counter() for _ in RAW_GRID],curves={m:{str(b):[Counter() for _ in GRID] for b in BASES} for m in METHODS},
            diagnostics=Counter(),timing=Counter(),sha=digest(r))
        for c,o in zip(r['clips'],old['clips']):
            assert c['identity_sha']==digest(o['identity']) and c['frames']==o['frames'] and c['raw_replay_exact']
            for j,q in enumerate(c['raw_curve']):
                assert q=={k:o['curves']['raw'][j][k] for k in q}
                g['raw'][j].update(q)
            for m,bb in c['curves'].items():
                assert m in METHODS and set(bb)=={str(b) for b in BASES}
                for b,rr in bb.items():
                    assert len(rr)==len(GRID)
                    for j,q in enumerate(rr):
                        assert q['tp']+q['fn']==q['gt']==c['raw_curve'][0]['gt']
                        assert q['frames']==c['frames'] and q['fp']>=0
                        assert q['small_tp']+q['small_fn']==q['small_gt']==c['raw_curve'][0]['small_gt']
                        if GRID[j]==1.01:assert q==c['raw_curve'][RAW_GRID.index(float(b))]
                        g['curves'][m][b][j].update(q)
            g['diagnostics'].update(c['diagnostics']);g['timing'].update(c['timing'])
        groups[k]=g
    return groups

def pick(groups):
    base={g:v['raw'][RAW_GRID.index(.4)] for g,v in groups.items()}
    policy={}
    for m in ('raw',*METHODS):
        options=[(t,None) for t in RAW_GRID] if m=='raw' else [(b,t) for b in BASES for t in GRID]
        candidates=[]
        for b,t in options:
            vals={g:(v['raw'][RAW_GRID.index(b)] if m=='raw' else v['curves'][m][str(b)][GRID.index(t)]) for g,v in groups.items()}
            if not all(q['tp']>=base[g]['tp'] and q['fp']<=base[g]['fp'] for g,q in vals.items()):continue
            tot=Counter()
            for q in vals.values():tot.update(q)
            candidates.append(dict(base=b,threshold=t,counts=tot,groups=vals))
        assert candidates
        policy[m]=max(candidates,key=lambda v:(v['counts']['tp'],-v['counts']['fp'],v['base'],v['threshold'] or 0))
    c=policy['product']['counts']
    controls={m:p['counts'] for m,p in policy.items() if m!='product'}
    gate=dict(extra_tp=c['tp']>controls['raw']['tp'],no_fp_increase=c['fp']<=controls['raw']['fp'],
        dominates_controls=all(c['tp']>=q['tp'] and c['fp']<=q['fp'] and (c['tp']>q['tp'] or c['fp']<q['fp']) for q in controls.values()))
    return dict(policy=policy,eligible=all(gate.values()),gate=gate)

def summarize(groups,policy):
    out={}
    for m,p in policy.items():
        b,t=p['base'],p['threshold']
        vs={g:(v['raw'][RAW_GRID.index(b)] if m=='raw' else v['curves'][m][str(b)][GRID.index(t)]) for g,v in groups.items()}
        s=Counter()
        for q in vs.values():s.update(q)
        out[m]=dict(base=b,threshold=t,counts=s,groups=vs)
    for tag in ('diagnostics','timing'):
        q=Counter()
        for v in groups.values():q.update(v[tag])
        out[tag]=q
    q=Counter()
    for v in groups.values():q.update(v['raw'][RAW_GRID.index(.4)])
    out['raw_fixed40']=q
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('calibrate','summary'),required=True)
    for k in ('runs','refs','output','policy'):p.add_argument('--'+k,type=Path)
    a=p.parse_args();rows=read_rows(a.runs,a.refs)
    fit={('mrsi',g) for g in TUNE}
    tune={g:v for (d,g),v in rows.items() if (d,g) in fit}
    if a.mode=='calibrate':
        assert set(rows)==fit
        out=pick(tune);out['tune_shas']={g:v['sha'] for g,v in tune.items()}
        atomic(a.output,out);print('OBJECT_GAP_CALIBRATION',json.dumps(out),flush=True);return
    assert set(rows)==fit|{('mrsi',g) for g in EVAL}|{('mot17',g) for g in ('02','09')}
    q=json.loads(a.policy.read_text());assert q['tune_shas']=={g:v['sha'] for g,v in tune.items()}
    assert {k:q[k] for k in ('policy','eligible','gate')}==pick(tune)
    out=dict(status='COMPLETE',calibration_eligible=q['eligible'],calibration_gate=q['gate'],policy_sha=digest(q),
        datasets={d:summarize({g:v for (dd,g),v in rows.items() if dd==d and (d!='mrsi' or g in EVAL)},q['policy']) for d in ('mrsi','mot17')},
        scope='Development transfer on previously inspected clips. Even if positive, not independent railway validation.')
    atomic(a.output,out);print('OBJECT_GAP_SUMMARY',json.dumps(out),flush=True)
if __name__=='__main__':main()
