"""Independent, standard-library audit of completed M8 Actions ZIP artifacts.
No inference or threshold choice on held-out groups; seed runs kept separate.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import zipfile

COMMIT = '1604e63fcb78b8953d8a9f59ef24a677a6d76933'
MODES = ('native', 'M6', 'M7', 'M8L', 'M8F', 'M8')
METHODS = ('raw', 'larger', *MODES)
EXPECTED = {(f, s) for f in range(3) for s in (42, 43)}
DEV = {'F:7.8','F:7.12','F:7.13','F:8.3','M:20201120','M:20201224','M:20210305','F:7.19','F:7.24','M:20201106','M:20210115'}


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def calibrate(tune, grid):
    groups = list(tune)
    base = [(tune[g]['fixed']['raw25']['tp'], tune[g]['fixed']['raw25']['fp']) for g in groups]
    models = {}
    for m in METHODS:
        a = [tune[g]['grid'][m] for g in groups]
        total = [tuple(sum(r[i][k] for r in a) for k in (0, 1)) for i in range(len(grid))]
        fp_ok = [i for i in range(len(grid)) if all(r[i][1] <= b[1] for r,b in zip(a,base))]
        keep = [i for i in fp_ok if all(r[i][0] >= b[0] for r,b in zip(a,base))]
        order = lambda i: (total[i][0], -total[i][1], grid[i])
        j = max(keep or fp_ok, key=order)
        k = max((i for i,v in enumerate(total) if v[1] <= sum(b[1] for b in base)),key=order)
        eligible = j in keep and (total[j][0]>sum(b[0] for b in base) or total[j][1]<sum(b[1] for b in base))
        models[m] = dict(threshold=grid[j],tp=total[j][0],fp=total[j][1],eligible=eligible,pooled_threshold=grid[k],pooled_tp=total[k][0],pooled_fp=total[k][1],per_group=[dict(group=g,tp=r[j][0],fp=r[j][1],base_tp=b[0],base_fp=b[1]) for g,r,b in zip(groups,a,base)])
    valid = [m for m in METHODS if models[m]['eligible']]
    selected = max(valid,key=lambda m:(models[m]['tp'],-models[m]['fp'],-METHODS.index(m))) if valid else 'raw25'
    return dict(groups=groups,selected=selected,methods=models,grid=grid,tune_sha=digest(tune))


def audit(path, manifests):
    with zipfile.ZipFile(path) as z:
        read = lambda n: json.loads(z.read(n))
        r,s,c,t = (read(n) for n in ('result.json','fit_state.json','calibration.json','tune_metrics.json'))
        key = (r['fold'],r['seed'])
        assert key in EXPECTED and (s['fold'],s['seed'])==key
        assert s['commit']==COMMIT and s['status']==r['status']=='COMPLETE'
        assert digest(s)==r['fit_sha'] and digest(c)==r['calibration_sha'] and c==r['calibration']
        assert s['roles']==r['roles'] and s['fit_manifest']==r['manifests']['fit']
        roles=r['roles']; gs=[set(roles[k]) for k in ('fit','tune','evaluation')]
        assert set.union(*gs)==DEV and sum(map(len,gs))==len(DEV)
        assert list(t)==roles['tune'] and list(r['evaluation'])==roles['evaluation']
        seen=set()
        for role,mm in r['manifests'].items():
            assert mm==read(role+'_manifest.json') and set(mm)==set(roles[role])
            for g,v in mm.items():
                assert len(v['selected'])==len(set(v['selected'])) and set(v['selected'])==set(v['done'])
                assert not seen.intersection(v['selected']);seen.update(v['selected'])
                assert v['frames']==sum(q=='scored' for q in v['done'].values())==len(v['identity'])
                assert {q['id'] for q in v['identity']}=={i for i,q in v['done'].items() if q=='scored'}
                if g in manifests:assert v==manifests[g],('different image/label identities',g)
                else:manifests[g]=v
        assert set(s['models'])==set(MODES)
        steps=4*max(v['frames'] for v in s['fit_manifest'].values())
        for m,v in s['models'].items():
            assert v['steps']==steps and v['exposure']=={g:steps for g in roles['fit']}
            assert v['frozen_state_verified'] and v['reopen_verified'] and v['detector_delta_l2']>0
            assert (v['corrector_delta_l2']>0)==(m!='native')
            expected=dict(rank_neck=m in ('M7','M8L','M8F','M8'),rank_corrector=m in ('M7','M8L','M8F','M8'),kd_logit_neck=m in ('M8L','M8'),kd_feature_neck=m in ('M8F','M8'))
            assert v['gradients']==expected,(m,v['gradients'])
            assert hashlib.sha256(z.read('weights/'+m+'.pt')).hexdigest()==v['sha256']
        assert calibrate(t,c['grid'])==c,'calibration mismatch'
        nchecks=0;totals={};violations=collections.defaultdict(list)
        for g,v in r['evaluation'].items():
            manifest=r['manifests']['evaluation'][g]
            assert (v['frames'],v['gt'])==(manifest['frames'],manifest['gt'])
            assert v['fixed']['selected']==v['fixed'][c['selected']]
            for m,ct in v['fixed'].items():
                assert ct['tp']+ct['fn']==ct['gt']==v['gt'] and ct['frames']==v['frames']
                assert ct['fp']==ct['duplicate']+ct['localization']+ct['background']
                if m=='selected':pass
                elif m in ('raw25','larger25'):
                    assert [ct['tp'],ct['fp']]==v['grid'][m[:-2]][c['grid'].index(.25)];nchecks+=1
                else:
                    pooled=m.endswith('_pooled');name=m.removesuffix('_pooled')
                    threshold=c['methods'][name]['pooled_threshold' if pooled else 'threshold']
                    assert [ct['tp'],ct['fp']]==v['grid'][name][c['grid'].index(threshold)];nchecks+=1
                totals.setdefault(m,collections.Counter()).update(ct)
                b=v['fixed']['raw25']
                if ct['tp']<b['tp'] or ct['fp']>b['fp']:violations[m].append(g)
        cap=totals['raw25']['fp'];matched={}
        for m in METHODS:
            a=[v['grid'][m] for v in r['evaluation'].values()]
            total=[tuple(sum(v[i][j] for v in a) for j in (0,1)) for i in range(len(c['grid']))]
            ix=max((i for i,v in enumerate(total) if v[1]<=cap),key=lambda i:(total[i][0],-total[i][1],c['grid'][i]))
            matched[m]=dict(tp=total[ix][0],fp=total[ix][1],cap=cap,threshold=c['grid'][ix])
        return key,dict(artifact=path.name,fold=key[0],seed=key[1],steps=steps,models_verified=len(MODES),calibration_policies_recomputed=len(METHODS),fixed_threshold_checks=nchecks,frames=totals['raw25']['frames'],gt=totals['raw25']['gt'],unique_fit_frames=sum(v['frames'] for v in s['fit_manifest'].values()),selected=c['selected'],eligible=[m for m,v in c['methods'].items() if v['eligible']],totals=totals,guard_violations=violations,retrospective_equal_fp=matched,per_group={g:v['fixed'] for g,v in r['evaluation'].items()},calibration=c)


def main():
    p=argparse.ArgumentParser();p.add_argument('archives',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True);p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    manifests={};runs={}
    for path in a.archives:
        k,r=audit(path,manifests);assert k not in runs;runs[k]=r
    complete=set(runs)==EXPECTED
    if a.require_complete:assert complete
    out=dict(status='COMPLETE' if complete else 'PARTIAL',completed=[list(k) for k in sorted(runs)],missing=[list(k) for k in sorted(EXPECTED-set(runs))],unique_group_manifests=len(manifests),models_verified=sum(v['models_verified'] for v in runs.values()),calibration_policies_recomputed=sum(v['calibration_policies_recomputed'] for v in runs.values()),fixed_threshold_checks=sum(v['fixed_threshold_checks'] for v in runs.values()),runs=[runs[k] for k in sorted(runs)],scope='Artifact audit only; grouped development CV, not independent source validation. Retrospective matched-FP values are diagnostic.')
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in out.items() if k!='runs'})
    for r in out['runs']:
        print(r['fold'],r['seed'],r['selected'],{m:[r['totals'][m][n] for n in ('tp','fp','fn')] for m in ('raw25','larger25','native_pooled','M6_pooled','M7_pooled','M8L_pooled','M8F_pooled','M8_pooled','M8','selected')})

if __name__=='__main__':main()
