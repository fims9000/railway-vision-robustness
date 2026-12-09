"""Exact threshold calibration and cross-domain descriptive replay."""
import argparse,json
from pathlib import Path
from collections import Counter
from object_window_confirmation import METHODS,BASES,blank,merge,at,best
from support_shards import atomic,digest
from run_remaining_groups import LARGE_SHA
FIT={'mot17:02','mot17:09'}
EVAL={'mot20:01','mot20:02','mot20:03','mot20:05'}
KEYS={'raw',*[f'{m}:{b}' for m in METHODS for b in BASES]}

def load(root,refs,previous):
    ref={}
    for p in refs.glob('**/result.json'):
        r=json.loads(p.read_text());key=r['dataset']+':'+r['group']
        assert key not in ref;ref[key]=r
    prev={}
    for p in previous.glob('**/window.json'):
        r=json.loads(p.read_text());key=r['dataset']+':'+r['group']
        assert key not in prev;prev[key]=r
    out={};diag={};sha={};seen=set();images=set()
    for p in root.glob('**/confirmation.json'):
        r=json.loads(p.read_text());key=r['dataset']+':'+r['group'];o=ref[key]
        assert key not in out and r['status']=='COMPLETE' and r['frozen_verified'] and r['weights_sha']==LARGE_SHA==o['weights_sha']
        assert r['reference_sha']==digest(o) and r['methods']==list(METHODS) and r['bases']==list(BASES)
        assert r['previous_sha']==(digest(prev[key]) if key in FIT else None)
        assert len(r['clips'])==len(o['clips']);sha[key]=digest(r)
        g={k:blank() for k in KEYS};d=Counter()
        for c,v in zip(r['clips'],o['clips']):
            assert c['identity']==v['identity'] and c['identity_sha']==digest(v['identity']) and c['raw_replay_exact']
            assert c['window_replay_exact']==(key in FIT) and c['frames']==len(c['identity'])
            for x in c['identity']:
                assert x['id'] not in seen and x['image_sha'] not in images;seen.add(x['id']);images.add(x['image_sha'])
            assert set(c['tables'])==KEYS
            for k,t in c['tables'].items():
                assert t['start']['frames']==c['frames']
                assert all(0<=float(s)<=1 for s in t['events'])
                merge(g[k],t)
            from temporal_features_fuzzy import GRID as raw_grid
            for t,q in zip(raw_grid,v['curves']['raw']):
                a=at(c['tables']['raw'],t);assert a=={k:q[k] for k in a}
            d.update(c['diagnostics'])
        out[key]=g;diag[key]=d
    return out,diag,sha

def fixed(rows,p):
    k='raw' if p['method']=='raw' else f"{p['method']}:{p['base']}"
    g={i:at(v[k],p['threshold']) for i,v in rows.items()};tot=Counter()
    for q in g.values():tot.update(q)
    return dict(counts=dict(tot),groups=g,base=p['base'],threshold=p['threshold'])

def main():
    p=argparse.ArgumentParser()
    for k in ('runs','refs','previous','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();rows,diag,sha=load(a.runs,a.refs,a.previous)
    assert set(rows)==FIT|EVAL
    fit={k:rows[k] for k in sorted(FIT)}
    ev={k:rows[k] for k in sorted(EVAL)}
    limits=lambda x:{g:at(v['raw'],.4) for g,v in x.items()}
    base=lambda x:fixed(x,dict(method='raw',base=None,threshold=.4))
    methods=('raw',*METHODS)
    policy={m:best(fit,m,limits(fit),True) for m in methods}
    c=policy['product_confirm']['counts'];raw=policy['raw']['counts']
    controls=('crop_only','mean_crop_only','mean_confirm_shared','mean_confirm_full','product','minimum')
    gate=dict(extra_tp=c['tp']>raw['tp'],no_fp_increase=c['fp']<=raw['fp'],
        dominates_controls=all(c['tp']>=policy[m]['counts']['tp'] and c['fp']<=policy[m]['counts']['fp'] and (c['tp']>policy[m]['counts']['tp'] or c['fp']<policy[m]['counts']['fp']) for m in controls))
    domains={}
    for name,x in [('mot17',fit),('mot20',ev)]:
        domains[name]=dict(raw_fixed40=base(x),fixed={m:fixed(x,policy[m]) for m in methods},
            exact_matched_fp={m:best(x,m,limits(x),False) for m in methods},
            diagnostics={g:diag[g] for g in x})
    out=dict(status='COMPLETE',policy=policy,gate=gate,eligible=all(gate.values()),
        domains=domains,shard_shas=sha,
        scope='New score rule selected only on two previously observed MOT17 development groups; MOT20 transfer also previously inspected. Exact matched-FP thresholds are retrospective; no railway validation or safety claim.')
    atomic(a.output,out)
    print('CONFIRM_SUMMARY',json.dumps(dict(gate=gate,domains={d:{m:v['counts'] for m,v in r['fixed'].items()} for d,r in domains.items()})),flush=True)
if __name__=='__main__':main()
