"""Aggregate completed scale diagnostics; no calibrated selection on external data."""
import argparse,json,hashlib
from pathlib import Path
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def merge(a,b):
    for k,v in b.items():
        if isinstance(v,dict):merge(a.setdefault(k,{}),v)
        else:a[k]=a.get(k,0)+v
def add(a,b):
    merge(a.setdefault('geometry',{}),b['geometry'])
    merge(a.setdefault('fixed',{}),b['fixed'])
    if 'grid' not in a:a['grid']=[[0,0] for v in b['grid']]
    a['grid']=[[u[0]+v[0],u[1]+v[1]] for u,v in zip(a['grid'],b['grid'])]
def main():
    p=argparse.ArgumentParser()
    for k in ('plan','shards','reference','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['plan_sha']==digest(plan)
    shards={};groups={};timing={};pixels=None
    for f in a.shards.glob('**/scale.json'):
        x=json.loads(f.read_text());i=x['shard']
        assert i not in shards and x['status']=='COMPLETE' and x['plan_sha']==digest(plan)
        assert x['ids']==x['done']==plan['shards'][i]['ids']
        shards[i]=x;merge(timing,x['timing'])
        if pixels is None:pixels=x['pixels']
        assert pixels==x['pixels']
        for g,ms in x['groups'].items():
            for m,v in ms.items():add(groups.setdefault(g,{}).setdefault(m,{}),v)
    assert set(shards)==set(range(len(plan['shards']))) and set(groups)==set(plan['groups'])
    total={}
    for g,ms in groups.items():
        for m,v in ms.items():
            assert v['geometry']['frames']==plan['groups'][g]
            for k,c in v['fixed'].items():
                assert c['tp']+c['fn']==c['gt'] and c['fp']==c['duplicate']+c['localization']+c['background']
                if m.endswith('_full896'):assert c==ref['per_group'][g][k]
            add(total.setdefault(m,{}),v)
    grid=(.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.65,.8,.9,1.01)
    cap=ref['totals']['raw25']['fp'];matched={}
    for m,v in total.items():
        assert v['geometry']['frames']==plan['frames'] and v['geometry']['gt']==plan['gt']
        i=max((i for i,q in enumerate(v['grid']) if q[1]<=cap),key=lambda i:(v['grid'][i][0],-v['grid'][i][1],grid[i]))
        matched[m]=dict(tp=v['grid'][i][0],fp=v['grid'][i][1],threshold=grid[i],cap=cap)
    out=dict(status='COMPLETE',plan_sha=digest(plan),totals=total,per_group=groups,timing_seconds=timing,input_pixels_per_frame=pixels,
             retrospective_equal_raw_fp_budget=matched,scope='Exploratory scale diagnosis on already examined cohort. No threshold fitting or external validation of selected method.')
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('SCALE_SUMMARY',json.dumps({m:{'geometry':v['geometry']['capacity'],'fixed':{k:[q['tp'],q['fp'],q['fn']] for k,q in v['fixed'].items()},'retrospective':matched[m]} for m,v in total.items()}),flush=True)
if __name__=='__main__':main()
