"""Prospective calibration only; no challenge selection."""
import argparse,json
from collections import Counter
from pathlib import Path
from integrated_temporal_neck import MODES,SEEDS,GRID
from temporal_fuzzy_plan import TUNE
from support_shards import atomic,digest
from run_support_shard import sha

def choose(curves,methods):
    def at(m,j):
        by={g:v[m][j] for g,v in curves.items()};tot=Counter()
        for x in by.values():tot.update(x)
        return dict(threshold=GRID[j],counts=dict(tot),groups=by)
    raw=at('raw',GRID.index(.4))
    policies={}
    for m in methods:
        options=[at(m,j) for j in range(len(GRID))]
        good=[v for v in options if all(v['groups'][g]['tp']>=raw['groups'][g]['tp'] for g in curves)]
        policies[m]=min(good,key=lambda v:(v['counts']['fp'],-v['counts']['tp'],-v['threshold'])) if good else None
    r=policies['raw'];seeds={}
    for s in SEEDS:
        controls=[r,policies[f'native_{s}'],policies[f'spatial_{s}']]
        q={m:policies[f'{m}_{s}'] for m in ('attention','product')}
        def gate(p):
            if p is None:return False
            return all(p['groups'][g]['tp']>=r['groups'][g]['tp'] and p['groups'][g]['fp']<=raw['groups'][g]['fp'] for g in curves) and r['counts']['fp']>0 and p['counts']['fp']<=.7*r['counts']['fp'] and all(p['counts']['tp']>=v['counts']['tp'] and p['counts']['fp']<=v['counts']['fp'] and (p['counts']['tp']>v['counts']['tp'] or p['counts']['fp']<v['counts']['fp']) for v in controls if v is not None)
        seeds[str(s)]={m:gate(p) for m,p in q.items()}
    eligible=[m for m in ('attention','product') if all(seeds[str(s)][m] for s in SEEDS)]
    return dict(baseline=raw,policies=policies,seeds=seeds,eligible=eligible,selected=eligible[0] if eligible else 'raw')

def main():
    p=argparse.ArgumentParser()
    for k in ('runs','models','v2-receipt','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    prior=json.loads(a.v2_receipt.read_text())
    refs={}
    for seed in SEEDS:
        path=a.models/f'v3-fit-{seed}';r=json.loads((path/'receipt.json').read_text())
        assert r['status']=='COMPLETE' and r['seed']==seed and r['frozen_verified']
        assert r['fit_manifest_sha']==prior['fit_manifest_sha'] and r['val_manifest_sha']==prior['val_manifest_sha']
        assert set(r['models'])==set(MODES)
        for m,v in r['models'].items():assert sha(path/(m+'.pt'))==v['sha256']
        refs[str(seed)]=digest(r)
    rows={};ids=set()
    seen={v['image_sha'] for k in ('fit_manifest','val_manifest') for rr in prior[k].values() for v in rr}
    methods=('raw',*(f'{m}_{s}' for s in SEEDS for m in MODES))
    for f in a.runs.glob('**/result.json'):
        r=json.loads(f.read_text());g=r['group'];assert g not in rows
        assert r['status']=='COMPLETE' and r['dataset']=='freight' and r['receipts']==refs and r['grid']==list(GRID)
        vals={m:[Counter() for _ in GRID] for m in methods}
        for c in r['clips']:
            assert c['raw_replay_exact'] and c['identity_sha']==digest(c['identity']) and c['frames']==len(c['identity'])
            for v in c['identity']:
                assert v['id'] not in ids and v['image_sha'] not in seen;ids.add(v['id'])
            for m,vs in vals.items():
                assert len(c['curves'][m])==len(GRID)
                for q,v in zip(vs,c['curves'][m]):
                    assert v['tp']+v['fn']==v['gt'] and v['frames']==c['frames'] and v['fp']>=0;q.update(v)
        rows[g]=vals
    assert set(rows)==set(TUNE) and len(ids)==64
    report=choose(rows,methods)
    report.update(status='COMPLETE_DEVELOPMENT_CALIBRATION',frames=len(ids),receipts=refs,
        scope='Previously inspected Freight development scenes, no independent test or safety claim.')
    atomic(a.output,report);print('V3_CALIBRATION',json.dumps(report),flush=True)
if __name__=='__main__':main()
