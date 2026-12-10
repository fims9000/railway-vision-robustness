"""Select FP-first policies on separate calibration groups, never challenge."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from temporal_refinement import MODES,GRID
from temporal_features_fuzzy import GRID as RAW_GRID
from run_temporal_refinement import FIT,MOT_TUNE,MOT_TEST,SEEDS,METHODS,combine
from temporal_fuzzy_plan import TUNE,EVAL
from run_scene_graph_tnorm import METRO_EVAL,METRO_PLAN_SHA
from run_remaining_groups import LARGE_SHA
from support_shards import digest,atomic

def row_counts(rows,m,t):
    j=(RAW_GRID if m=='raw' else GRID).index(t)
    v={g:r['curves'][m][j] for g,r in rows.items()}
    q=Counter()
    for x in v.values():q.update(x)
    return dict(threshold=t,counts=dict(q),groups=v)

def choose(rows):
    base=row_counts(rows,'raw',.4);res={}
    for m in METHODS:
        opts=[row_counts(rows,m,t) for t in (RAW_GRID if m=='raw' else GRID)]
        yes=[x for x in opts if all(v['tp']>=base['groups'][g]['tp'] for g,v in x['groups'].items())]
        res[m]=max(yes,key=lambda x:(-x['counts']['fp'],x['counts']['tp'],x['threshold'])) if yes else None
    raw=res['raw'];assert raw is not None
    # The bank is an important strong control: improvement from extra
    # proposals alone is not attributable to learned temporal processing.
    controls=[res[k] for k in ('raw','bank') if res[k] is not None]
    selected={}
    for s in SEEDS:
        keys=[f'{m}_{s}' for m in MODES]
        spatial=res[f'spatial_{s}']
        cmp=controls+([spatial] if spatial is not None else [])
        temporal=[k for k in keys[1:] if res[k] is not None]
        candidate=min(temporal,key=lambda k:(res[k]['counts']['fp'],-res[k]['counts']['tp'],keys.index(k))) if temporal else None
        a=res[candidate] if candidate else None
        gate=dict(feasible=a is not None,fp30=bool(a and raw['counts']['fp']>0 and a['counts']['fp']<=.7*raw['counts']['fp']),
            no_tp_loss=bool(a and all(a['groups'][g]['tp']>=raw['groups'][g]['tp'] for g in rows)),
            beats_controls=bool(a and all(a['counts']['tp']>=b['counts']['tp'] and a['counts']['fp']<=b['counts']['fp'] and
                (a['counts']['tp']>b['counts']['tp'] or a['counts']['fp']<b['counts']['fp']) for b in cmp)))
        selected[str(s)]=dict(candidate=candidate,eligible=all(gate.values()),gate=gate,
            selected=candidate if all(gate.values()) else 'raw')
    return dict(raw_fixed40=base,policies=res,seeds=selected)

def read_rows(root,receipt):
    out={};ids=set()
    fit_ids={v['id'] for rr in receipt['fit_manifest'].values() for v in rr}
    fit_images={v['image_sha'] for rr in receipt['fit_manifest'].values() for v in rr}
    for p in root.glob('**/result.json'):
        r=json.loads(p.read_text());key=(r['dataset'],r['group'])
        assert key not in out and r['status']=='COMPLETE' and r['frozen_verified']
        assert r['weights_sha']==LARGE_SHA and r['bundle_sha']==receipt['bundle_sha'] and r['fit_manifest_sha']==receipt['fit_manifest_sha']
        assert r['raw_grid']==list(RAW_GRID) and r['grid']==list(GRID)
        rr=r['clips'];assert rr
        for c in rr:
            assert c['identity_sha']==digest(c['identity']) and c['frames']==len(c['identity'])==sum(c['segments'])
            assert set(c['curves'])==set(METHODS)
            for v in c['identity']:
                assert v['id'] not in ids and v['id'] not in fit_ids and v['image_sha'] not in fit_images;ids.add(v['id'])
            for m,vs in c['curves'].items():
                assert len(vs)==len(RAW_GRID if m=='raw' else GRID)
                for q in vs:
                    assert q['tp']+q['fn']==q['gt']==c['curves']['raw'][0]['gt']
                    assert q['frames']==c['frames'] and q['fp']>=0
        if key[0]=='freight':assert all(c['raw_replay_exact'] for c in rr)
        if key[0]=='metro':
            assert r['plan_sha']==METRO_PLAN_SHA
            selected={v['id'] for v in r['checked']}
            scored={v['id'] for c in rr for v in c['identity']}
            assert len(selected)==r['selected'] and scored|set(r['excluded'])==selected and not scored&set(r['excluded'])
            assert len(scored)>=math.ceil(.75*len(selected))
        out[key]=dict(**combine(rr),source_sha=digest(r))
    return out

def subset(rows,d,groups):
    return {d+':'+g:rows[d,g] for g in groups}

def evaluate(rows,cal):
    r={}
    for m,p in cal['policies'].items():
        r[m]=row_counts(rows,m,p['threshold']) if p is not None else None
    r['raw_fixed40']=row_counts(rows,'raw',.4)
    r['selected']={s:r[x['selected']] for s,x in cal['seeds'].items()}
    d=Counter()
    for v in rows.values():d.update(v['diagnostics'])
    r['diagnostics']=dict(d)
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('calibrate','summary'),required=True)
    for k in ('runs','receipt','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--policy',type=Path);a=p.parse_args()
    receipt=json.loads(a.receipt.read_text());assert receipt['status']=='COMPLETE' and receipt['frozen_verified']
    rows=read_rows(a.runs,receipt)
    tune={('freight',g) for g in TUNE}
    mot=receipt['mot_tune'];assert tuple(mot)==MOT_TUNE
    cal=dict(bundle_sha=receipt['bundle_sha'],fit_manifest_sha=receipt['fit_manifest_sha'],
        tune_shas={g:rows['freight',g]['source_sha'] for g in TUNE},
        freight=choose(subset(rows,'freight',TUNE)),mot17=choose(mot))
    if a.mode=='calibrate':
        assert set(rows)==tune;atomic(a.output,cal)
        print('REFINEMENT_CALIBRATION',json.dumps({d:{'seeds':cal[d]['seeds'],'counts':{m:p['counts'] if p else None for m,p in cal[d]['policies'].items()}} for d in ('freight','mot17')}),flush=True)
        return
    assert cal==json.loads(a.policy.read_text())
    assert set(rows)==tune|{('freight',g) for g in EVAL}|{('metro',g) for g in METRO_EVAL}|{('mot17',g) for g in MOT_TEST}
    result=dict(status='COMPLETE',calibration=cal,policy_sha=digest(cal),domains={
        'freight':evaluate(subset(rows,'freight',EVAL),cal['freight']),
        'metro':evaluate(subset(rows,'metro',METRO_EVAL),cal['freight']),
        'mot17':evaluate(subset(rows,'mot17',MOT_TEST),cal['mot17'])},
        scope='Previously observed development groups; real trained temporal head, not independent final railway validation.')
    atomic(a.output,result)
    print('REFINEMENT_SUMMARY',json.dumps({d:{m:x['counts'] if x else None for m,x in v.items() if m in METHODS} for d,v in result['domains'].items()}),flush=True)
if __name__=='__main__':main()
