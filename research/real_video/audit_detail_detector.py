"""Audit both completed seeds, identical data, weights, policies and counts."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from detail_detector import calibrate,summarize,MODES,GRID,SEEDS,EPOCHS
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    for k in ('plan','runs','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());runs={};identity={}
    for f in a.runs.glob('**/result.json'):
        r=json.loads(f.read_text());parent=f.parent;s=r['seed']
        assert s not in runs and s in SEEDS and r['status']=='COMPLETE' and r['plan_sha']==digest(plan)
        read=lambda n:json.loads((parent/n).read_text())
        fit=read('fit_state.json');fm=read('fit_manifest.json');t=read('tune.json');c=read('challenge.json');p=read('policy.json')
        assert fit['status']==fm['status']==t['status']==c['status']=='COMPLETE' and fit['seed']==s
        assert digest(fit)==r['fit_sha']==p['fit_sha'] and digest(fm)==fit['fit_manifest_sha']
        assert digest(t)==p['tune_sha'] and digest(p)==r['policy_sha'] and digest(c)==r['challenge_sha']
        assert set(fit['models'])==set(MODES)
        expected_steps=EPOCHS*max(v['frames'] for v in plan['development'].values() if v['role']=='fit')
        for m,x in fit['models'].items():
            assert x['steps']==expected_steps and x['frozen_state_verified'] and x['reopen_verified'] and x['head_gradient'] and x['initial_identity_verified']
            assert x['detail_gradient']==(m!='native_head') and x['delta_l2']>0
            assert hashlib.sha256((parent/'weights'/(m+'.pt')).read_bytes()).hexdigest()==x['sha256']
        assert fit['models']['phase_detail']['trainable']==fit['models']['pooled_detail']['trainable']
        for role,rows in [('fit',fm['identity']),('tune',t['identity']),('challenge',c['identity'])]:
            ids=[v['id'] for v in rows];expected=[i for sh in plan['shards'] if sh['role']==role for i in sh['ids']]
            assert ids==expected and len(ids)==len(set(ids)) and len(ids)==plan['roles'][role]['frames']
            assert sum(v['gt'] for v in rows)==plan['roles'][role]['gt']
            if role in identity:assert rows==identity[role]
            else:identity[role]=rows
        assert calibrate(t['groups'])==p['policy']
        assert summarize(c['groups'],p['policy'])==r['summary']
        for q in (t,c):
            for g,ms in q['groups'].items():
                for m,grid in ms.items():
                    assert len(grid)==len(GRID)
                    for x in grid:
                        assert x['tp']+x['fn']==x['gt']==x['tp75']+x['fn75'] and x['tp75']<=x['tp']
                        assert x['fp']==x['duplicate']+x['localization']+x['background']
                        assert x['tp']+x['fp']==x['tp75']+x['fp75']
        runs[s]=r
    assert set(runs)==set(SEEDS)
    out=dict(status='COMPLETE',plan_sha=digest(plan),roles=plan['roles'],verified_weights=6,verified_policies=16,
        seeds=runs,scope='Two repeated training seeds on identical development routes; not independent datasets.')
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('DETAIL_ALL_SEEDS',json.dumps({s:{m:{k:v['counts'] for k,v in q.items()} for m,q in r['summary'].items()} for s,r in runs.items()}),flush=True)
if __name__=='__main__':main()
