"""Predeclared A/B repeat audit; no selection of the better repeat."""
import argparse,json
from collections import Counter
from pathlib import Path
from object_window_confirmation import METHODS,BASES,blank,merge,at,best
from run_cached_window_confirmation import verify_local
from support_shards import atomic,digest
from run_remaining_groups import LARGE_SHA

KEYS={'raw',*[f'{m}:{b}' for m in METHODS for b in BASES]}
CONTROLS=('crop_only','mean_crop_only','mean_confirm_shared','mean_confirm_full','product','minimum','mean_shared','mean_full')

def load(root):
    repeat={};clips={};historical={};hashes={}
    for path in root.glob('*/result.json'):
        r=json.loads(path.read_text());e=json.loads(path.with_name('evidence.json').read_text())
        key=(r['repeat'],r['group'])
        assert key not in repeat and key[0] in ('a','b') and key[1] in ('02','09')
        assert r['status']==e['status']=='COMPLETE' and r['frozen_verified'] and e['frozen_verified']
        for k in ('dataset','group','repeat','weights_sha','reference_sha','previous_sha','environment'):assert r[k]==e[k]
        assert r['weights_sha']==LARGE_SHA and r['evidence_sha']==digest(e)
        assert r['methods']==list(METHODS) and r['bases']==list(BASES) and len(r['clips'])==len(e['clips'])==2
        g={k:blank() for k in KEYS};frame_map={};d=Counter()
        for c,v in zip(r['clips'],e['clips']):
            assert c['clip']==v['clip'] and c['evidence_sha']==digest(v)
            assert c['raw_replay_exact'] and c['same_input_prefix_exact']
            assert c['frames']==len(v['frames'])==48 and set(c['tables'])==KEYS
            for k,t in c['tables'].items():
                assert t['start']['frames']==c['frames'];merge(g[k],t)
            for x in v['frames']:
                i=x['identity']['id'];assert i not in frame_map
                verify_local(x['schedules'],x['local'])
                frame_map[i]=dict(identity=x['identity'],raw=digest(x['raw']),schedules=digest(x['schedules']),local=digest(x['local']))
            d['curve_differences']+=len(c['previous_curve_differences'])
            d['clips_with_query_differences']+=bool(c['previous_query_changes'])
        repeat[key]=g;clips[key]=frame_map;historical[str(key)]=dict(d);hashes[str(key)]=r['evidence_sha']
    assert set(repeat)=={(r,g) for r in ('a','b') for g in ('02','09')}
    differences={}
    for g in ('02','09'):
        a,b=clips['a',g],clips['b',g];assert a.keys()==b.keys()
        assert all(a[k]['identity']==b[k]['identity'] for k in a)
        differences[g]={m:sum(a[k][m]!=b[k][m] for k in a) for m in ('raw','schedules','local')}
    return repeat,historical,differences,hashes

def fixed(groups,p):
    k='raw' if p['method']=='raw' else f"{p['method']}:{p['base']}"
    g={i:at(v[k],p['threshold']) for i,v in groups.items()}
    tot=Counter()
    for q in g.values():tot.update(q)
    return dict(counts=dict(tot),groups=g,base=p['base'],threshold=p['threshold'])

def compare(v,other):
    return v['counts']['tp']>=other['counts']['tp'] and v['counts']['fp']<=other['counts']['fp'] and (v['counts']['tp']>other['counts']['tp'] or v['counts']['fp']<other['counts']['fp'])

def gate(rows,baseline):
    x=rows['product_confirm'];raw=rows['raw']
    return dict(no_group_regression=all(x['groups'][g]['tp']>=v['tp'] and x['groups'][g]['fp']<=v['fp'] for g,v in baseline.items()),
        extra_tp=x['counts']['tp']>raw['counts']['tp'],no_fp_increase=x['counts']['fp']<=raw['counts']['fp'],
        dominates_controls=all(compare(x,rows[m]) for m in CONTROLS))

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows,historical,differences,hashes=load(a.runs)
    fit={g:rows['a',g] for g in ('02','09')};check={g:rows['b',g] for g in ('02','09')}
    limits=lambda x:{g:at(v['raw'],.4) for g,v in x.items()}
    methods=('raw',*METHODS)
    policy={m:best(fit,m,limits(fit),True) for m in methods}
    fixed_a={m:fixed(fit,policy[m]) for m in methods};fixed_b={m:fixed(check,policy[m]) for m in methods}
    gates={'fit_a':gate(fixed_a,limits(fit)),'repeat_b':gate(fixed_b,limits(check))}
    out=dict(status='COMPLETE',policy=policy,fixed_a=fixed_a,fixed_b=fixed_b,gates=gates,
        eligible=all(v for q in gates.values() for v in q.values()),
        historical_replay=historical,frame_prediction_differences=differences,evidence_hashes=hashes,
        scope='Previously observed MOT17 groups only. A fixes thresholds; B is computational replication on identical images, not independent data validation. The historical strict replay trial remains failed.')
    atomic(a.output,out)
    print('CACHE_SUMMARY',json.dumps(dict(gates=gates,eligible=out['eligible'],historical=historical,frame_differences=differences,
        fixed_a={m:v['counts'] for m,v in fixed_a.items()},fixed_b={m:v['counts'] for m,v in fixed_b.items()})),flush=True)
if __name__=='__main__':main()
