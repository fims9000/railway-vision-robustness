"""Expand only the four locked public-train fit routes; retain tune/challenge exactly."""
import json,zipfile
from collections import Counter,defaultdict
from pathlib import PurePosixPath
from railbench_transfer import (build_plan,open_archive,LOCKED_PLAN_SHA,
    SOURCE_SHA,ROWS_SHA,ROOT,OBJ,get_bounded,h,csv_rows,split_annotations,
    person_gt,resolve_image)
from support_shards import digest

ROLES={'fit':('Biederitz_Leipzig','Hamburg_Frankfurt','Hannover_BadBentheim','Magdeburg_Leipzig'),
       'tune':('Itzehoe_Westerland','Rheine_Berlin')}
SOURCE_COUNTS={'Biederitz_Leipzig':100,'Hamburg_Frankfurt':88,'Hannover_BadBentheim':113,
               'Magdeburg_Leipzig':106,'Itzehoe_Westerland':129,'Rheine_Berlin':45}
LIMIT=48
MAX_FRAMES=32
MAX_BYTES=320*1024*1024

def role_for(source):
    return next((r for r,g in ROLES.items() if source in g),None)

def pack(rows):
    parts=[];n=0
    for v in rows:
        k=v['info'].compress_size+65536
        assert k<=MAX_BYTES
        if not parts or len(parts[-1])>=MAX_FRAMES or n+k>MAX_BYTES or parts[-1][0]['role']!=v['role']:
            parts.append([]);n=0
        parts[-1].append(v);n+=k
    return parts

def detail_plan(z,prior):
    assert digest(prior)=='648824d4bc2b9213aec85e5a84aa8ca0f226c11bad9731e656c9d4112ef33c17'
    old,shards=build_plan(z)
    assert digest(old)==LOCKED_PLAN_SHA
    previous=[dict(r,role='challenge') for s in shards for r in s]
    old_ids={r['id'] for r in previous}
    source_raw=get_bounded(ROOT+'overview_datasets.csv',2*1024*1024)
    meta_raw=get_bounded(OBJ+'data_overview.csv',2*1024*1024)
    assert h(source_raw)==SOURCE_SHA and h(meta_raw)==ROWS_SHA
    src=csv_rows(source_raw);meta=csv_rows(meta_raw)
    for name in SOURCE_COUNTS:
        s=[r for r in src if r['dataset_name']==name]
        assert len(s)==1 and s[0]['web_link'].strip().lower()=='directly shared'
        assert role_for(name) is not None
    train=[r for r in meta if r['split']=='train']
    assert len(meta)==2500 and len(train)==1500
    grouped={g:[r for r in train if r['original_dataset']==g] for g in SOURCE_COUNTS}
    assert {g:len(v) for g,v in grouped.items()}==SOURCE_COUNTS
    ann=get_bounded(OBJ+'annotations.zip',12*1024*1024)
    _,ab,doc=split_annotations(ann,'train')
    assert h(ab)==old['annotation_sha'] and h(ann)==old['annotation_archive_sha']
    ims={int(v['id']):v for v in doc['images']}
    assert set(ims)=={int(r['ID']) for r in train} and len(ims)==1500
    infos={v.filename:v for v in z.infolist() if not v.is_dir()}
    byname=defaultdict(list)
    for v in infos.values():byname[PurePosixPath(v.filename).name].append(v)
    # Select before looking at annotations. No replacement of ignored frames.
    uid=lambda r:digest([r['original_dataset'],r['original_scene'],r['original_camera'],r['original_frame_id'],int(r['ID'])])
    chosen={g:(sorted(v,key=uid) if role_for(g)=='fit' else sorted(v,key=uid)[:LIMIT]) for g,v in grouped.items()}
    chosen_ids={int(r['ID']) for v in chosen.values() for r in v}
    byid=defaultdict(list)
    for a in doc['annotations']:
        if int(a['image_id']) in chosen_ids:byid[int(a['image_id'])].append(a)
    report={};rows=[]
    for g,v in chosen.items():
        rec=dict(role=role_for(g),eligible=len(grouped[g]),selected=[uid(r) for r in v],excluded=[],frames=0,gt=0,empty=0)
        report[g]=rec
        for r in v:
            ii=int(r['ID']);im=ims[ii];w,hh=int(r['image_width']),int(r['image_height'])
            assert (w,hh)==(int(im['width']),int(im['height'])) and min(w,hh)>0
            assert PurePosixPath(r['image_name']).name==PurePosixPath(im['file_name']).name
            id=uid(r);assert id not in old_ids
            gt=person_gt(byid[ii],w,hh)
            if gt is None:rec['excluded'].append(id);continue
            info=resolve_image(r,infos,byname)
            rows.append(dict(id=id,role=role_for(g),group=g,source=g,info=info,gt=gt,width=w,height=hh))
            rec['frames']+=1;rec['gt']+=len(gt);rec['empty']+=int(not len(gt))
        assert rec['frames']>0 and rec['frames']+len(rec['excluded'])==len(rec['selected'])
    for role in ROLES:assert sum(v['gt'] for v in report.values() if v['role']==role)>0
    rows.sort(key=lambda r:(r['role'],r['group'],r['id']))
    rows.extend(previous)
    assert len({r['id'] for r in rows})==len(rows)
    parts=pack(rows)
    plan=dict(schema=1,scope='Development only, public train, no hidden test; challenge is previously inspected, not independent final evidence.',
        source_sha=SOURCE_SHA,metadata_sha=ROWS_SHA,annotation_sha=h(ab),challenge_plan_sha=LOCKED_PLAN_SHA,
        development=report,roles={r:dict(frames=sum(v['role']==r for v in rows),gt=sum(len(v['gt']) for v in rows if v['role']==r)) for r in ('fit','tune','challenge')},
        shards=[dict(index=i,role=s[0]['role'],ids=[r['id'] for r in s],frames=len(s),gt=sum(len(r['gt']) for r in s),groups=dict(Counter(r['group'] for r in s)),compressed_bytes=sum(r['info'].compress_size for r in s)) for i,s in enumerate(parts)])
    assert plan['roles']['challenge']=={'frames':144,'gt':236}
    # Reuse every former fit image, and keep both other cohorts exactly.
    for g,v in prior['development'].items():
        if v['role']=='fit':
            assert set(v['selected'])<=set(report[g]['selected'])
            assert set(v['excluded'])<=set(report[g]['excluded'])
            assert len(report[g]['selected'])==SOURCE_COUNTS[g]
        else:assert v==report[g]
    for role in ('tune','challenge'):
        assert plan['roles'][role]==prior['roles'][role]
        assert [x for s in plan['shards'] if s['role']==role for x in s['ids']]==[x for s in prior['shards'] if s['role']==role for x in s['ids']]
    plan['previous_plan_sha']=digest(prior)
    plan['scope']='Expanded development fit routes only; unchanged tune and previously inspected challenge; no official val/test or independent final claim.'
    return plan,parts

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from support_shards import atomic
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);a=p.parse_args()
    f=open_archive(180)
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:plan,_=detail_plan(z,json.loads(a.prior.read_text()))
        atomic(a.output,plan)
        print('DETAIL_PLAN',json.dumps({'roles':plan['roles'],'groups':{k:{j:v[j] for j in ('role','frames','gt','empty')} for k,v in plan['development'].items()},'shards':len(plan['shards']),'sha':digest(plan)}),flush=True)
    finally:f.session.close()
