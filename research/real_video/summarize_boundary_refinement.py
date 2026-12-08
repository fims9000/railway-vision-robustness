"""Check all predeclared tune/challenge shards and compare fixed policies."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    for k in ('plan','reference','shards','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());ref=json.loads(a.reference.read_text())
    assert ref['status']=='COMPLETE' and ref['policy']['plan_sha']==digest(plan)
    shards={};groups={};identity=None;support=Counter();timing=Counter()
    expected={s['index'] for s in plan['shards'] if s['role'] in ('tune','challenge')}
    def add_group(g,v):
        for m,q in v.items():
            dest=g.setdefault(m,{k:[Counter() for _ in row] for k,row in q.items()})
            for k,row in q.items():
                for x,y in zip(dest[k],row):x.update(y)
    for f in a.shards.glob('**/boundary.json'):
        x=json.loads(f.read_text());i=x['shard'];r=plan['shards'][i]
        assert i in expected and i not in shards and x['status']=='COMPLETE' and x['plan_sha']==digest(plan)
        assert x['ids']==x['done']==r['ids'] and x['role']==r['role']
        ident=(x['weights_sha'],x['grid'])
        if identity is None:identity=ident
        assert ident==identity;shards[i]=x
        support.update(x['support']);timing.update(x['timing'])
        for g,v in x['groups'].items():add_group(groups.setdefault(x['role'],{}).setdefault(g,{}),v)
    assert set(shards)==expected
    grid=identity[1];modes=('raw','vote','dfl_vote')
    totals={}
    for role,gs in groups.items():
        assert set(gs)==set(ref[role+'_curves'])
        tot=totals.setdefault(role,{})
        for g,v in gs.items():
            assert set(v)==set(modes)
            for m,q in v.items():
                for i,t in enumerate(grid):
                    c=q['grid'][i];c75=q['grid75'][i];base=v['raw']['grid'][i]
                    assert c['tp']+c['fn']==c['gt'] and c['tp']+c['fp']==base['tp']+base['fp']
                    assert c['fp']==c['duplicate']+c['localization']+c['background']
                    assert c75['tp']<=c['tp'] and c75['tp']+c75['fn']==c75['gt'] and c75['tp']+c75['fp']==base['tp']+base['fp']
                    if m=='raw':assert c==ref[role+'_curves'][g]['raw'][ref['policy']['grid'].index(t)]
            add_group(tot,v)
        assert all(q['grid'][0]['frames']==plan['roles'][role]['frames'] and q['grid'][0]['gt']==plan['roles'][role]['gt'] for q in tot.values())
    tune=groups['tune'];base={g:v['raw']['grid'][grid.index(.4)] for g,v in tune.items()}
    policy={};challenge={}
    for m in modes:
        tt=totals['tune'][m]['grid']
        fp=[i for i in range(len(grid)) if all(v[m]['grid'][i]['fp']<=base[g]['fp'] for g,v in tune.items())]
        keep=[i for i in fp if all(v[m]['grid'][i]['tp']>=base[g]['tp'] for g,v in tune.items())]
        order=lambda i:(tt[i]['tp'],-tt[i]['fp'],grid[i])
        j=max(keep or fp,key=order);k=max((i for i,v in enumerate(tt) if v['fp']<=sum(b['fp'] for b in base.values())),key=order)
        policy[m]={'strict':dict(threshold=grid[j],eligible=bool(keep),tune=tt[j]),'pooled':dict(threshold=grid[k],tune=tt[k])}
        challenge[m]={}
        for name,i in [('fixed40',grid.index(.4)),('strict',j),('pooled',k)]:
            challenge[m][name]=dict(threshold=grid[i],counts=totals['challenge'][m]['grid'][i],counts75=totals['challenge'][m]['grid75'][i],
                per_group={g:v[m]['grid'][i] for g,v in groups['challenge'].items()},
                violations=[g for g,v in groups['challenge'].items() if v[m]['grid'][i]['tp']<v['raw']['grid'][grid.index(.4)]['tp'] or v[m]['grid'][i]['fp']>v['raw']['grid'][grid.index(.4)]['fp']])
    out=dict(status='COMPLETE',plan_sha=digest(plan),grid=grid,roles={r:plan['roles'][r] for r in groups},groups=groups,
             totals=totals,policy=policy,challenge=challenge,support=support,timing=timing,
             scope='Exploratory development only; no external method selection or independent generalization claim.')
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('BOUNDARY_SUMMARY',json.dumps(challenge),flush=True)
if __name__=='__main__':main()
