"""Frozen external RGB transfer on provenance-qualified RAIL-BENCH val.

No training, threshold search, hidden test access, or exported images/labels.
Metadata and archive identity pinned; deterministic bounded range shards.
"""
import argparse, csv, hashlib, io, json, os, re, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse, parse_qs
import numpy as np
from audit_railbench_source import ROOT, OBJ, get_bounded
from support_shards import atomic, digest

SOURCE_SHA='f9cef21bf183fbffe640b1645e3579425730d324c33ece41d7f280191e912bb6'
ROWS_SHA='e8e08f270c3f1320bb0d69f40db148d5a94b8dc0072d3fd2b963b19606b354f6'
JOINT_SHA='3b4e0d98455c31828479c417c9ecada30085a3b00fccf6d6bb3e9426ac8e5ff4'
CAL_SHA='5df9c9127ee74f80f56fc0c55e7c581db7600d055aa0f7b66a51b2f1e002dfe7'
ARCH_SHA='76e1898650915210e4e1f33e9928903a6f4acf4b205b2084959a13357c34eb3b'
JOINT_COMMIT='bc799d37a89134cdfcfbdc018b2f77174245fbfc'
DENSE_COMMIT='8addfcf9039f0a35f44274ba0527023198ba6e60'
WHITELIST=('Hannover_BadBentheim','Leipzig_Hannover','Itzehoe_Westerland','Hamburg_Bremen',
    'Hamburg_Itzehoe','GED_Berlin','Magdeburg_Leipzig','Biederitz_Leipzig','Hamburg_Frankfurt',
    'Goettingen_Hannover','Regensburg_Fuerth','Rheine_Berlin','Schelklingen_Gammertingen','Dreiseenbahn')
THRESHOLDS={
    'raw25':('raw',.25),'raw30':('raw',.30),'larger25':('larger',.25),'larger40':('larger',.40),
    'neck30':('neck',.30),'neck65':('neck',.65),'M3score':('M3score',.50),
    'M2b':('M2b',.65),'M2b_pooled':('M2b',.25),'M6':('M6',.80),'M6_pooled':('M6',.65),
    'M7':('M7',.65),'M7_pooled':('M7',.40)}
EXTERNAL_SPLIT='train'
EXPECTED_SOURCES={'Dreiseenbahn':26,'GED_Berlin':122,'Schelklingen_Gammertingen':33}
LOCKED_PLAN_SHA='fee108d0c08e0c0fdf11b9e08e2a5d362e0ff9b8c9872eb67735d59d1879ea2e'
MAX_SHARD=400*1024*1024
MAX_FRAMES=40

def h(b):return hashlib.sha256(b).hexdigest()
def norm(s):return re.sub(r'[^a-z0-9]','',s.lower())
def csv_rows(raw):
    t=raw.decode('utf-8-sig')
    rows=list(csv.DictReader(io.StringIO(t),dialect=csv.Sniffer().sniff(t[:16384],delimiters=',;\t')))
    assert rows and all(None not in x for x in rows)
    return rows

def video_ids(s):
    out=set()
    for u in re.findall(r'https?://[^\s,;<>"]+',s):
        v=urlparse(u.rstrip(').]'));host=v.hostname or ''
        if host in ('www.youtube.com','youtube.com','m.youtube.com'):
            id=parse_qs(v.query).get('v',[''])[0] if v.path=='/watch' else v.path.split('/')[-1] if v.path.startswith(('/shorts/','/live/','/embed/')) else ''
        elif host in ('youtu.be','www.youtu.be'):id=v.path.strip('/')
        else:continue
        if re.fullmatch(r'[A-Za-z0-9_-]{11}',id):out.add(id)
    return out

def source_groups(sources):
    by=defaultdict(list)
    for r in sources:by[norm(r['dataset_name'])].append(r)
    accepted={}
    for name in WHITELIST:
        matches=by.get(norm(name),[])
        if len(matches)!=1:continue
        r=matches[0]
        if any(x in (r['dataset_name']+' '+r.get('note','')).lower() for x in ('osdar','mrsi')):continue
        v=video_ids(r['web_link'])
        if v:accepted[name]=v
    # Merge sources that explicitly share at least one original video.
    components=[{k} for k in sorted(accepted)]
    changed=True
    while changed:
        changed=False
        for i in range(len(components)):
            a=set().union(*(accepted[k] for k in components[i]))
            j=next((j for j in range(i+1,len(components)) if a&set().union(*(accepted[k] for k in components[j]))),None)
            if j is not None:
                components[i]|=components.pop(j);changed=True;break
    return {k:'+'.join(sorted(c)) for c in components for k in c},accepted

def person_gt(annotations,w,hgt):
    rows=[]
    for a in annotations:
        if int(a['category_id'])!=5:continue
        # Exclude full frame for ambiguous person labels; do not score
        # a crowd region as background or pretend it is a single instance.
        assert a['ignore'] in (0,1,False,True) and a['iscrowd'] in (0,1,False,True)
        if a['ignore'] or a['iscrowd']:return None
        x,y,bw,bh=map(float,a['bbox'])
        assert np.isfinite([x,y,bw,bh]).all() and bw>0 and bh>0
        xx=max(0.,x);yy=max(0.,y);x2=min(w,x+bw);y2=min(hgt,y+bh)
        assert x2>xx and y2>yy
        rows.append([0,0,xx,yy,x2-xx,y2-yy,1,1,1.])
    return np.asarray(rows,float).reshape(-1,9)

def split_annotations(raw,split=EXTERNAL_SPLIT):
    assert split in ('train','val'), 'hidden test prohibited'
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[n for n in z.namelist() if n.lower().endswith('.json') and re.search(r'(^|[/_.-])'+split+r'(?![a-z])',n.lower())]
        matches=[]
        for n in names:
            assert z.getinfo(n).file_size<30*1024*1024
            b=z.read(n);obj=json.loads(b)
            if isinstance(obj,dict) and {'images','categories','annotations'}<=set(obj) and any(int(c['id'])==5 and c['name'].lower()=='person' for c in obj['categories']):matches.append((n,b,obj))
        assert len(matches)==1,('expected one public person annotation JSON',names,[v[0] for v in matches])
        return matches[0]

def resolve_image(row,infos,byname):
    name=PurePosixPath(row['image_name']).name
    path=row['image_path'].replace('\\','/').lstrip('./')
    candidates=[v for v in byname.get(name,[]) if not re.search(r'(^|/)(val|test)(/|$)',v.filename.lower())]
    exact=[v for v in candidates if v.filename==path or v.filename.endswith('/'+path) or v.filename==path.rstrip('/')+'/'+name or v.filename.endswith('/'+path.rstrip('/')+'/'+name)]
    if exact:candidates=exact
    assert len(candidates)==1,('image mapping not unique',name,[v.filename for v in candidates])
    return candidates[0]

def build_plan(z):
    raw_sources=get_bounded(ROOT+'overview_datasets.csv',2*1024*1024)
    raw_rows=get_bounded(OBJ+'data_overview.csv',2*1024*1024)
    assert h(raw_sources)==SOURCE_SHA and h(raw_rows)==ROWS_SHA,'public metadata changed; stop for explicit provenance re-audit'
    src=csv_rows(raw_sources);meta=csv_rows(raw_rows)
    mapping,links=source_groups(src)
    ann=get_bounded(OBJ+'annotations.zip',12*1024*1024)
    aname,ab,doc=split_annotations(ann)
    val=[r for r in meta if r['split']==EXTERNAL_SPLIT]
    assert len(meta)==2500 and len(val)==1500
    eligible=[r for r in val if r['original_dataset'] in mapping]
    assert dict(Counter(r['original_dataset'] for r in eligible))==EXPECTED_SOURCES,'source inventory changed'
    eligible_ids={int(r['ID']) for r in eligible}
    ims={int(v['id']):v for v in doc['images']}
    assert len(ims)==len(doc['images'])==len(val)
    byid=defaultdict(list)
    for a in doc['annotations']:
        if int(a['image_id']) in eligible_ids:byid[int(a['image_id'])].append(a)
    assert set(ims)=={int(r['ID']) for r in val},'metadata/public annotation ID mismatch'
    infos={v.filename:v for v in z.infolist() if not v.is_dir()}
    byname=defaultdict(list)
    for v in infos.values():byname[PurePosixPath(v.filename).name].append(v)
    selected=[]; exclusions=Counter(); source_counts=Counter()
    for row in val:
        source=row['original_dataset'];source_counts[source]+=1
        if source not in mapping:exclusions['unverified_source']+=1;continue
        assert 'osdar' not in source.lower() and 'mrsi' not in source.lower()
        iid=int(row['ID']);v=ims[iid]
        w,hh=int(row['image_width']),int(row['image_height'])
        assert (w,hh)==(int(v['width']),int(v['height'])) and w>0 and hh>0
        assert PurePosixPath(row['image_name']).name==PurePosixPath(v['file_name']).name
        gt=person_gt(byid[iid],w,hh)
        if gt is None:exclusions['ambiguous_person_frame']+=1;continue
        info=resolve_image(row,infos,byname)
        uid=digest([source,row['original_scene'],row['original_camera'],row['original_frame_id'],iid])
        selected.append(dict(id=uid,group=mapping[source],source=source,scene=digest([source,row['original_scene']]),info=info,gt=gt,width=w,height=hh))
    assert selected and len({v['id'] for v in selected})==len(selected),(dict(mapping),dict(source_counts),dict(exclusions))
    assert len(selected)+sum(exclusions.values())==1500
    # All qualified val frames; no label-count sampling. Deterministic
    # packing by compressed bytes and count only, not by predictions.
    selected.sort(key=lambda v:v['id']);shards=[];size=0
    for v in selected:
        n=v['info'].compress_size+65536
        assert n<=MAX_SHARD
        if not shards or len(shards[-1])>=MAX_FRAMES or size+n>MAX_SHARD:shards.append([]);size=0
        shards[-1].append(v);size+=n
    out=dict(schema=1,scope='External RAIL-BENCH public train used exclusively as held-out transfer; verified named source videos; crowd/ignore person frames excluded; no hidden test; no training.',split=EXTERNAL_SPLIT,
        source_sha=SOURCE_SHA,metadata_sha=ROWS_SHA,annotation_sha=h(ab),annotation_archive_sha=h(ann),annotation_member=aname,
        source_groups=mapping,source_video_counts={k:len(v) for k,v in links.items()},source_val_counts=dict(source_counts),
        exclusions=dict(exclusions),frames=len(selected),gt=sum(len(v['gt']) for v in selected),
        groups=dict(Counter(v['group'] for v in selected)),
        positive_groups=sorted({v['group'] for v in selected if len(v['gt'])}),
        shards=[dict(index=i,ids=[v['id'] for v in s],frames=len(s),gt=sum(len(v['gt']) for v in s),compressed_bytes=sum(v['info'].compress_size for v in s)) for i,s in enumerate(shards)])
    return out,shards

def load_joint_models(a):
    import torch
    from ultralytics import YOLO
    from run_motion import SHA
    from run_remaining_groups import LARGE_SHA
    from architecture_screen import make_model
    from joint_rank import make_joint
    from dense_rank import Correction
    from run_support_shard import sha
    assert sha(a.weights)==SHA
    base=YOLO(str(a.weights)).model.float().eval()
    for p in base.parameters():p.requires_grad_(False)
    large=YOLO('yolov8s.pt').model.float().eval();assert sha('yolov8s.pt')==LARGE_SHA
    state=json.loads((a.joint/'fit_state.json').read_text())
    cal=json.loads((a.calibration/'calibration.json').read_text())
    ref=json.loads((a.reference/'fit_state.json').read_text())
    ds=json.loads((a.dense/'fit_state.json').read_text())
    assert state['status']=='COMPLETE' and state['commit']==JOINT_COMMIT and digest(state)==JOINT_SHA
    assert digest(cal)==CAL_SHA and cal['training_sha']==JOINT_SHA and cal['selected']=='M3score'
    assert ref['status']=='COMPLETE' and digest(ref)==ARCH_SHA
    assert ds['status']=='COMPLETE' and ds['commit']==DENSE_COMMIT and ds['source_training_sha']==ARCH_SHA
    models={'raw':(base,None),'larger':(large,None)}
    neck,_=make_model(base,'neck_head');w=a.reference/'weights'/'neck_head.pt'
    assert sha(w)==ref['models']['neck_head']['sha256']
    neck.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True);models['neck']=(neck.eval(),None)
    corr=Correction('score_rank').eval();w=a.dense/'weights'/'score_rank.pt'
    assert sha(w)==ds['models']['score_rank']['sha256']
    corr.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True);models['M3score']=(base,corr)
    for m in ('M2b','M6','M7'):
        net,c=make_joint(base,m);w=a.joint/'weights'/(m+'.pt')
        assert sha(w)==state['models'][m]['sha256']
        d=torch.load(w,map_location='cpu',weights_only=True)
        net.load_state_dict(d['model'],strict=True)
        if c is not None:c.load_state_dict(d['correction'],strict=True)
        models[m]=(net.eval(),c)
    for k,(m,t) in THRESHOLDS.items():
        name={'neck':'native_neck'}.get(m,m)
        if k not in ('raw25','larger25'):
            q=cal['methods'][name]
            assert t in (q['threshold'],q['pooled_threshold'])
    return models

def resume_result(path,identity,shard):
    """Reuse only an exact identity and a verified contiguous prefix."""
    fresh=dict(status='INCOMPLETE',**identity,done=[],groups={},timing={})
    if path is None or not path.is_file():return fresh
    old=json.loads(path.read_text())
    assert all(digest(old[k])==digest(v) for k,v in identity.items()),'resume identity mismatch'
    assert old['status'] in ('INCOMPLETE','COMPLETE')
    done=old['done'];assert done==identity['ids'][:len(done)]
    if old['status']=='COMPLETE':assert done==identity['ids']
    expected=defaultdict(lambda:[0,0])
    for r in shard[:len(done)]:
        expected[r['group']][0]+=1;expected[r['group']][1]+=len(r['gt'])
    assert set(old['groups'])==set(expected)
    for g,ms in old['groups'].items():
        assert set(ms)==set(THRESHOLDS)
        for c in ms.values():
            assert (c['frames'],c['gt'])==tuple(expected[g])
            assert c['tp']+c['fn']==c['gt'] and c['fp']==c['duplicate']+c['localization']+c['background']
    return old

def open_archive(seconds=2400):
    import requests
    from run_support_shard import DeadlineZip
    class RetryZip(DeadlineZip):
        def fetch(self,start,end):
            for attempt in range(3):
                try:return super().fetch(start,end)
                except (requests.exceptions.ConnectionError,requests.exceptions.Timeout,requests.exceptions.ChunkedEncodingError):
                    if attempt==2 or self.remaining()<10:raise
                    time.sleep(2**(attempt+1))
    for attempt in range(3):
        try:return RetryZip(OBJ+'images.zip',time.monotonic()+seconds)
        except (requests.exceptions.ConnectionError,requests.exceptions.Timeout,requests.exceptions.ChunkedEncodingError):
            if attempt==2:raise
            time.sleep(2**(attempt+1))

def score_shard(a,f,z,plan,shard):
    import cv2,torch
    from dual_infer import prepare,unpack
    from joint_rank import forward_raw
    from dense_rank import capture,fp_types
    from architecture_aggregate import sum_counters
    torch.set_num_threads(2);cv2.setNumThreads(2)
    identity=dict(plan_sha=digest(plan),shard=a.index,ids=[r['id'] for r in shard],thresholds=THRESHOLDS,joint_sha=JOINT_SHA,calibration_sha=CAL_SHA)
    result=resume_result(a.resume,identity,shard);atomic(a.output,result)
    if result['status']=='COMPLETE':
        print('RAILBENCH_REUSED_COMPLETE',a.index,len(result['done']),flush=True);return
    models=load_joint_models(a)
    bygroup=result['groups'];done=result['done'];timing=Counter(result['timing']);result['timing']=timing
    for i in range(len(done),len(shard),4):
        rows=shard[i:i+4];ims=[]
        f.prefetch(z,[r['info'] for r in rows])
        for r in rows:
            # ZipFile verifies entry CRC. No unselected image decompression.
            b=z.read(r['info']);im=cv2.imdecode(np.frombuffer(b,dtype=np.uint8),cv2.IMREAD_COLOR)
            assert im is not None and im.shape[:2]==(r['height'],r['width']),('decode/dimension error',r['id'])
            ims.append(im)
        f.blocks.clear()
        X,meta=prepare(ims,896)
        with torch.no_grad():
            for m,(net,c) in models.items():
                t0=time.monotonic()
                if m=='M3score':
                    p,fe,lo,_=capture(net,X);pred=c.correct(p,fe,lo)
                elif c is None:pred=net(X)[0]
                else:pred=forward_raw(net,X,c)[0]
                boxes=unpack(pred,meta,896);timing[m]+=time.monotonic()-t0
                for r,b in zip(rows,boxes):
                    g=bygroup.setdefault(r['group'],{})
                    for name,(method,t) in THRESHOLDS.items():
                        if method!=m:continue
                        cts=dict(fp_types(r['gt'],b[b[:,4]>=t]),gt=len(r['gt']),frames=1)
                        g[name]=sum_counters((g.get(name,{}),cts))
        done.extend(r['id'] for r in rows)
        result['received_bytes']=f.received;atomic(a.output,result)
        print('RAILBENCH_PROGRESS',a.index,len(done),len(shard),flush=True)
    assert done==result['ids']
    result['status']='COMPLETE';atomic(a.output,result)
    print('RAILBENCH_SHARD_COMPLETE',a.index,len(done),sum(len(v['gt']) for v in shard),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('plan');q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('score');q.add_argument('--output',type=Path,required=True);q.add_argument('--plan',type=Path,required=True);q.add_argument('--index',type=int,required=True)
    for name in ('weights','joint','reference','dense','calibration'):q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--resume',type=Path)
    a=p.parse_args();f=open_archive()
    try:
        assert f.size==24152122813
        with zipfile.ZipFile(f) as z:
            plan,shards=build_plan(z)
            assert digest(plan)==LOCKED_PLAN_SHA,'locked plan mismatch'
            if a.command=='plan':
                atomic(a.output,plan);print('RAILBENCH_PLAN',json.dumps(plan),flush=True)
            else:
                locked=json.loads(a.plan.read_text());assert plan==locked,'external cohort changed'
                assert 0<=a.index<len(shards);score_shard(a,f,z,plan,shards[a.index])
    finally:f.session.close()

if __name__=='__main__':main()
