"""Predeclared development-only leave-one-recording-out calibration."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def merge(a,b):
    for k,v in b.items():
        if isinstance(v,dict):merge(a.setdefault(k,{}),v)
        else:a[k]=a.get(k,0)+v
def add(a,b):
    a['frames']=a.get('frames',0)+b['frames'];a['gt']=a.get('gt',0)+b['gt'];merge(a.setdefault('fixed',{}),b['fixed'])
    if 'grid' not in a:a['grid']=[[0,0] for _ in b['grid']]
    a['grid']=[[u[0]+v[0],u[1]+v[1]] for u,v in zip(a['grid'],b['grid'])]
def evaluate(groups,grid):
    methods=tuple(next(iter(groups.values())))
    by_fold={};totals={}
    for held in sorted(groups):
        train=[g for g in groups if g!=held];base=[groups[g]['full1792']['fixed']['0.4'] for g in train]
        record={}
        for m in methods:
            a=[groups[g][m]['grid'] for g in train];total=[[sum(q[i][k] for q in a) for k in (0,1)] for i in range(len(grid))]
            fp_ok=[i for i in range(len(grid)) if all(q[i][1]<=b['fp'] for q,b in zip(a,base))]
            keep=[i for i in fp_ok if all(q[i][0]>=b['tp'] for q,b in zip(a,base))]
            eligible=bool(keep)
            order=lambda i:(total[i][0],-total[i][1],grid[i])
            j=max(keep or fp_ok,key=order);k=max((i for i,v in enumerate(total) if v[1]<=sum(b['fp'] for b in base)),key=order)
            v=groups[held][m]
            for label,idx in [('strict',j),('pooled',k)]:
                tp,fp=v['grid'][idx]
                rec=dict(tp=tp,fp=fp,fn=v['gt']-tp,gt=v['gt'],frames=v['frames'])
                record.setdefault(m,{})[label]=dict(threshold=grid[idx],tune_tp=total[idx][0],tune_fp=total[idx][1],eligible=eligible if label=='strict' else None,held_counts=rec)
                merge(totals.setdefault(label,{}).setdefault(m,{}),rec)
        by_fold[held]=dict(tune_groups=train,methods=record,reference=groups[held]['full1792']['fixed']['0.4'])
    return dict(by_held_recording=by_fold,totals=totals,scope='Development-only leave-one-recording-out; no independent source or final calibrated policy.')
def main():
    p=argparse.ArgumentParser()
    for k in ('plan','reference','shards','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['plan_sha']==digest(plan)
    shards={};groups={};timing={};identity=None
    for f in a.shards.glob('**/fusion.json'):
        x=json.loads(f.read_text());i=x['shard']
        assert i not in shards and x['status']=='COMPLETE' and x['plan_sha']==digest(plan)
        assert x['ids']==x['done']==plan['shards'][i]['ids']
        ident={k:x[k] for k in ('weights_sha','pixels','grid')}
        if identity is None:identity=ident
        assert ident==identity;shards[i]=x;merge(timing,x['timing_seconds'])
        for g,ms in x['groups'].items():
            for m,v in ms.items():add(groups.setdefault(g,{}).setdefault(m,{}),v)
    assert set(shards)==set(range(len(plan['shards']))) and set(groups)==set(plan['groups'])
    total={}
    for g,ms in groups.items():
        assert set(ms)==set(identity['pixels'])
        for m,v in ms.items():
            assert v['frames']==plan['groups'][g]
            for t,c in v['fixed'].items():
                assert c['tp']+c['fn']==v['gt'] and c['frames']==v['frames'] and c['fp']==c['duplicate']+c['localization']+c['background']
                assert [c['tp'],c['fp']]==v['grid'][identity['grid'].index(float(t))]
                if m in ('full896','full1792'):
                    assert c==ref['per_group'][g]['larger_'+m]['fixed']['larger25' if t=='0.25' else 'larger40']
            add(total.setdefault(m,{}),v)
    assert all(v['frames']==plan['frames'] and v['gt']==plan['gt'] for v in total.values())
    cv=evaluate(groups,identity['grid'])
    out=dict(status='COMPLETE',plan_sha=digest(plan),identity=identity,totals=total,per_group=groups,timing_seconds=timing,development_cv=cv,
             scope='Already inspected RAIL-BENCH source; one candidate plus matched controls; no final policy selection or independent result.')
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('SCALE_FUSION_SUMMARY',json.dumps({'fixed':{m:{t:[v['tp'],v['fp'],v['fn']] for t,v in q['fixed'].items()} for m,q in total.items()},'cv':cv['totals']}),flush=True)
if __name__=='__main__':main()
