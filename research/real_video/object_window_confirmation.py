"""Object-level temporal evidence: controlled confirmation and exact FP frontier.

No additional image queries versus the seven-frame experiment. T-norm
conjunction of two neighboring recognitions is used as corroboration of
actual local visual evidence, not as a mandatory multiplicative penalty.
"""
from collections import Counter
import math
import numpy as np
from visual import iou
import object_window_recheck as prior

BASES=prior.BASES
OLD=prior.METHODS
METHODS=(*OLD,'mean_crop_only','product_confirm','mean_confirm_shared','mean_confirm_full')
MEAN_SCHEDULE={'mean_full','mean_crop_only','mean_confirm_full'}

def corroborate(local,temporal):
    """S_product(local,T_product(local,temporal)), bounded in [0,1]."""
    assert 0<=local<=1 and 0<=temporal<=1
    return local+(1-local)*local*temporal

def score_rules(a,b,l):
    assert all(0<=x<=1 for x in (a,b,l))
    q=a*b;m=(a+b)/2
    return dict(mean_crop_only=l,product_confirm=corroborate(l,q),
        mean_confirm_shared=corroborate(l,m),mean_confirm_full=corroborate(l,m))

def recheck(im,rows,infer):
    schedules,local,stats=prior.recheck(im,rows,infer)
    for rule in ('product','mean'):
        seeds={tuple(r['seed']):r for r in schedules[rule]}
        assert len(seeds)==len(schedules[rule])
        for r in local[rule]:
            a,b=seeds[tuple(r['seed'])]['e']
            l=float(r['box'][4])
            r['scores'].update(score_rules(a,b,l))
    return schedules,local,stats

def output(raw,local,base,method,threshold):
    assert base in BASES and method in METHODS
    out=list(raw[raw[:,4]>=base].copy())
    for r in sorted(local,key=lambda a:-a['scores'][method]):
        s=r['scores'][method]
        if s<threshold or len(out)>=prior.CAP:continue
        b=r['box']
        if iou(b[:4],np.asarray(out).reshape(-1,5)[:,:4]).max(initial=0)<prior.NMS:
            out.append(np.r_[b[:4],s])
    return np.asarray(out,dtype=float).reshape(-1,5)

def blank():
    return dict(start=Counter(),events={})

def add_event(table,score,before,after):
    assert math.isfinite(score) and 0<=score<=1
    d={k:int(after[k]-before[k]) for k in before if after[k]!=before[k]}
    if d:table['events'].setdefault(repr(float(score)),Counter()).update(d)

def add_prefix(table,original,extra,measure):
    """Exact prefix event curve, including ties. Base geometry is immutable.

    measure must be a pure frame metric. Original/candidate order is kept,
    even for tied scores, to reproduce the declared matching implementation.
    """
    original=np.asarray(original,dtype=float).reshape(-1,5)
    extra=np.asarray(extra,dtype=float).reshape(-1,5)
    b=measure(original);table['start'].update(b)
    for s in sorted(set(map(float,extra[:,4])),reverse=True):
        q=measure(np.vstack((original,extra[extra[:,4]>=s])))
        assert q['tp']>=b['tp'] and q['fp']>=b['fp']
        assert q['gt']==b['gt'] and q['frames']==b['frames']
        add_event(table,s,b,q);b=q

def merge(dst,src):
    dst['start'].update(src['start'])
    for s,v in src['events'].items():
        dst['events'].setdefault(s,Counter()).update(v)
    return dst

def at(table,threshold):
    c=Counter(table['start'])
    for s,d in table['events'].items():
        if float(s)>=threshold:c.update(d)
    return dict(c)

def validate_counts(c):
    assert c['tp']+c['fn']==c['gt'] and c['small_tp']+c['small_fn']==c['small_gt']
    assert all(v>=0 for v in c.values())

def options(groups,key):
    """All distinct operating points of one method; one threshold across groups."""
    cur={g:Counter(v[key]['start']) for g,v in groups.items()}
    events={}
    for g,v in groups.items():
        for s,q in v[key]['events'].items():
            events.setdefault(float(s),{})[g]=q
    total=Counter()
    for q in cur.values():total.update(q)
    def row(t):
        validate_counts(total)
        return dict(threshold=t,counts=dict(total),groups={g:dict(q) for g,q in cur.items()})
    yield row(1.01)
    for s,change in sorted(events.items(),reverse=True):
        for g,q in change.items():cur[g].update(q);total.update(q)
        yield row(s)

def best(groups,method,limits,strict):
    keys=['raw'] if method=='raw' else [f'{method}:{b}' for b in BASES]
    eligible=[]
    for k in keys:
        for q in options(groups,k):
            if strict:
                if not all(q['groups'][g]['tp']>=v['tp'] and q['groups'][g]['fp']<=v['fp'] for g,v in limits.items()):continue
            elif q['counts']['fp']>sum(v['fp'] for v in limits.values()):continue
            eligible.append(dict(**q,base=None if k=='raw' else float(k.split(':')[1]),method=method))
    assert eligible
    return max(eligible,key=lambda v:(v['counts']['tp'],-v['counts']['fp'],v['base'] or 0,v['threshold']))
