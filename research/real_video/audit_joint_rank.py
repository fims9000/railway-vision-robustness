"""Independent audit of downloaded GitHub Actions checkpoints; no training or selection on test."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import zipfile

JOINT = 'bc799d37a89134cdfcfbdc018b2f77174245fbfc'
DENSE = '8addfcf9039f0a35f44274ba0527023198ba6e60'
TUNE = ('F:7.19','F:7.24','M:20201106','M:20210115')
TEST = ('F:7.11','F:7.28','F:7.31','F:8.6','M:20201112','M:20201113','M:20210226')
STRESS = ('IR:20201029','IR:20201106')
METHODS = ('raw','larger','native_head','native_neck','M3','M3score','M2b','M4','M5','M6','M7')
KEYS = ('tp','fp','fn','duplicate','localization','background','gt','frames')
FIXED = {'raw25':('raw',.25),'larger25':('larger',.25),'neck30':('native_neck',.30)}

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def load(paths):
    joint, dense, policies, artifacts = {}, {}, [], {}
    for p in paths:
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.endswith('calibration.json'):
                    j=json.loads(z.read(n))
                    if 'M7' in j.get('methods',{}): policies.append(j)
                elif n.endswith('checkpoint.json'):
                    s=json.loads(z.read(n)); commit=s['identity']['commit']
                    key=(s['cohort'],s['identity']['group'])
                    if commit not in (JOINT,DENSE): continue
                    dest=joint if commit==JOINT else dense
                    assert key not in dest, ('duplicate shard',key,p)
                    dest[key]=s
                    if commit==JOINT: artifacts['/'.join(key)]=p.name
    assert len(policies)==1, 'provide the joint calibration artifact'
    return joint,dense,policies[0],artifacts

def audit(joint,dense,cal):
    assert tuple(cal['groups'])==TUNE and set(cal['methods'])==set(METHODS)
    t=[joint['tune',g] for g in TUNE]; grid=cal['grid']
    base=[(s['raw25']['tp'],s['raw25']['fp']) for s in t]
    assert (sum(x[0] for x in base),sum(x[1] for x in base))==(cal['base_tp'],cal['base_fp'])
    assert [digest({k:s[k] for k in ('identity','ids','done','grid')}) for s in t]==cal['shard_sha']
    valid=[]
    for m in METHODS:
        rows=[s['grid'][m] for s in t]
        total=[tuple(map(sum,zip(*(r[i] for r in rows)))) for i in range(len(grid))]
        fp_ok=[i for i in range(len(grid)) if all(r[i][1]<=b[1] for r,b in zip(rows,base))]
        keep=[i for i in fp_ok if all(r[i][0]>=b[0] for r,b in zip(rows,base))]
        order=lambda i:(total[i][0],-total[i][1],grid[i])
        i=max(keep or fp_ok,key=order); k=max((j for j in range(len(grid)) if total[j][1]<=cal['base_fp']),key=order)
        elig=i in keep and (total[i][0]>cal['base_tp'] or total[i][1]<cal['base_fp'])
        q=cal['methods'][m]
        assert (q['threshold'],q['tp'],q['fp'],q['eligible'])==(grid[i],*total[i],elig),m
        assert (q['pooled_threshold'],q['pooled_tp'],q['pooled_fp'])==(grid[k],*total[k]),m
        assert q['per_group']==[dict(group=g,tp=r[i][0],fp=r[i][1],base_tp=b[0],base_fp=b[1]) for g,r,b in zip(TUNE,rows,base)]
        if elig: valid.append(m)
    chosen=max(valid,key=lambda m:(cal['methods'][m]['tp'],-cal['methods'][m]['fp'],-METHODS.index(m))) if valid else 'raw25'
    assert chosen==cal['selected']
    seen=set(); matched=[]; threshold_checks=0
    for key,s in joint.items():
        coh,g=key; assert s['status']=='COMPLETE' and s['identity']['training_sha']==cal['training_sha']
        ids=s['ids']; done=s['done']; assert len(ids)==len(set(ids)) and set(ids)==set(done) and not seen.intersection(ids),key
        seen.update(ids); assert sum(v=='scored' for v in done.values())==s['frames'],key
        assert s['raw25']['tp']+s['raw25']['fn']==s['gt']
        if key in dense:
            d=dense[key]; assert (ids,done,s['frames'],s['gt'],s['raw25'])==(d['ids'],d['done'],d['frames'],d['gt'],d['raw25']),key
            matched.append('/'.join(key))
        if coh=='tune': continue
        assert s['identity']['calibration_sha']==digest(cal),key
        for m,v in s['counts'].items():
            assert all(v[k]>=0 for k in KEYS) and v['tp']+v['fn']==s['gt'] and v['gt']==s['gt'] and v['frames']==s['frames'],(key,m)
            assert v['fp']==v['duplicate']+v['localization']+v['background'],(key,m)
            if m=='selected': assert v==s['counts'][chosen],key; continue
            if m in FIXED: model,threshold=FIXED[m]
            else:
                pooled=m.endswith('_pooled'); model=m.removesuffix('_pooled')
                if model not in cal['methods']: continue
                threshold=cal['methods'][model]['pooled_threshold' if pooled else 'threshold']
            assert [v['tp'],v['fp']]==s['grid'][model][grid.index(threshold)],(key,m)
            threshold_checks+=1
    result={}
    for modality,groups in [('RGB',TEST),('IR',STRESS)]:
        for cohort in ('replay','tail'):
            parts=[joint[cohort,g] for g in groups if (cohort,g) in joint]
            total={}; per=[]
            for s in parts:
                per.append({'group':s['identity']['group'],'frames':s['frames'],'gt':s['gt'],'counts':s['counts']})
                for m,v in s['counts'].items():
                    total.setdefault(m,collections.Counter()).update(v)
            result[modality+'_'+cohort]={'groups_complete':len(parts),'groups_expected':len(groups),'missing':[g for g in groups if (cohort,g) not in joint], 'frames':sum(s['frames'] for s in parts),'gt':sum(s['gt'] for s in parts),'totals':total,'per_group':per}
    return {'calibration_selected':chosen,'calibration_sha':digest(cal),'calibration_methods_recomputed':len(METHODS),'unique_selected_frame_ids':len(seen),'prior_shards_matched':sorted(matched),'fixed_threshold_count_checks':threshold_checks,'complete':all(v['groups_complete']==v['groups_expected'] for v in result.values()),'cohorts':result}

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--require-complete',action='store_true'); a=p.parse_args()
    j,d,c,artifacts=load(sorted(a.directory.glob('*.zip'))); r=audit(j,d,c);r['artifacts']=artifacts
    if a.require_complete: assert r['complete'] and len(r['prior_shards_matched'])==22, 'missing joint or prior shards'
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print({k:v for k,v in r.items() if k not in ('cohorts','artifacts','prior_shards_matched')})
    for k,v in r['cohorts'].items():
        print(k,v['groups_complete'],v['groups_expected'],v['frames'],v['gt'])
        for m in ('raw25','larger25','neck30','native_head_pooled','M2b_pooled','M6_pooled','M7_pooled','M7','selected'):
            if m in v['totals']: print(m,*(v['totals'][m][n] for n in ('tp','fp','fn')))

if __name__=='__main__':main()
