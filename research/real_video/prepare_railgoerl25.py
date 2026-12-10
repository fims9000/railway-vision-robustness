"""Acquire a new public RGB source. Select windows without images/labels/model scores.
Only the official CC0 RGB resource. Never read the unverified pseudo labels.
"""
import argparse,hashlib,json,re,zipfile
from collections import Counter,defaultdict
from pathlib import Path,PurePosixPath
from urllib.parse import urlparse
import requests
from PIL import Image
import io,shutil

CKAN='https://data.fid-move.de/api/3/action/package_show'
PACKAGE='3e431e45-4889-41e2-a5f5-503ec48045ad'
RESOURCE='1f8416ae-c715-4056-9860-951cca6bd5e1'
SIZE=1583089206
ARCHIVE_SHA='ebe97caef37e1746b006615e50cda04ef4c48556e092923fd66539fa3e4b2cf6'
# Locked source-name inventory, observed before reading any image content.
EXPECTED_GROUPS={
    "imgs/rosbag2_11_11_00_crossing_55m/2025-09-09_XRAISE_rosbag2_2025_09_09-11_11_00_": 788,
    "imgs/rosbag2_11_36_27_crossing_25m_hard_negatives/2025-09-09_XRAISE_rosbag2_2025_09_09-11_36_27_": 25,
    "imgs/rosbag2_11_40_05_crossing_25m/2025-09-09_XRAISE_rosbag2_2025_09_09-11_40_05_": 860,
    "imgs/rosbag2_12_05_11_walking_towards1/2025-09-09_XRAISE_rosbag2_2025_09_09-12_05_11_": 126,
    "imgs/rosbag2_12_07_55_walking_towards2/2025-09-09_XRAISE_rosbag2_2025_09_09-12_07_55_": 126,
    "imgs/rosbag2_12_11_45_walking_towards3/2025-09-09_XRAISE_rosbag2_2025_09_09-12_11_45_": 116,
    "imgs/rosbag2_12_19_52_sitting/2025-09-09_XRAISE_rosbag2_2025_09_09-12_19_52_": 97,
    "imgs/rosbag2_12_34_54_sitting_standing1/2025-09-09_XRAISE_rosbag2_2025_09_09-12_34_54_": 97,
    "imgs/rosbag2_12_40_25_sitting_standing2/2025-09-09_XRAISE_rosbag2_2025_09_09-12_40_25_": 99,
    "imgs/rosbag2_12_46_19_standing/2025-09-09_XRAISE_rosbag2_2025_09_09-12_46_19_": 121,
    "imgs/rosbag2_14_21_48_stroller_walking_towards/2025-09-09_XRAISE_rosbag2_2025_09_09-14_21_48_": 65,
    "imgs/rosbag2_14_24_10_stroller_walking_away/2025-09-09_XRAISE_rosbag2_2025_09_09-14_24_10_": 53,
    "imgs/rosbag2_14_27_59_stroller_crossing_far/2025-09-09_XRAISE_rosbag2_2025_09_09-14_27_59_": 53,
    "imgs/rosbag2_14_30_26_stroller_crossing_close/2025-09-09_XRAISE_rosbag2_2025_09_09-14_30_26_": 178,
    "imgs/rosbag2_14_42_17_lying_adversarial_attack1/2025-09-09_XRAISE_rosbag2_2025_09_09-14_42_17_": 28,
    "imgs/rosbag2_14_43_24_lying1/2025-09-09_XRAISE_rosbag2_2025_09_09-14_43_24_": 55,
    "imgs/rosbag2_14_44_43_lying2/2025-09-09_XRAISE_rosbag2_2025_09_09-14_44_43_": 53,
    "imgs/rosbag2_14_46_03_lying3/2025-09-09_XRAISE_rosbag2_2025_09_09-14_46_03_": 47,
    "imgs/rosbag2_14_47_29_crouching/2025-09-09_XRAISE_rosbag2_2025_09_09-14_47_29_": 52,
    "imgs/rosbag2_14_48_48_lying_adversarial_attack2/2025-09-09_XRAISE_rosbag2_2025_09_09-14_48_48_": 58,
    "imgs/rosbag2_15_03_00_fuzzy1/2025-09-09_XRAISE_rosbag2_2025_09_09-15_03_00_": 105,
    "imgs/rosbag2_15_10_51_fuzzy2/2025-09-09_XRAISE_rosbag2_2025_09_09-15_10_51_": 115,
    "imgs/rosbag2_15_25_00_fuzzy3/2025-09-09_XRAISE_rosbag2_2025_09_09-15_25_00_": 98,
    "imgs/rosbag2_15_28_11_fuzzy4/2025-09-09_XRAISE_rosbag2_2025_09_09-15_28_11_": 86
}
CALIBRATION_PREFIX='imgs/rosbag2_11_05_40_calib/'
CALIB=re.compile(r'calib|checker|chess|schach',re.I)
FRAME=re.compile(r'^(.*?)([0-9]+)$')
WINDOW=12
MAX_WINDOWS=8
SALT='railgoerl25-blind-v1-2026-12-10'

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(b):return hashlib.sha256(b).hexdigest()

def acquire(dst):
    with requests.get(CKAN,params={'id':PACKAGE},timeout=(15,45)) as r:
        r.raise_for_status();p=r.json()['result']
    assert p['id']==PACKAGE and p['license_id']=='CC0 1.0'
    z=next(r for r in p['resources'] if r['id']==RESOURCE)
    assert int(z['size'])==SIZE and z['name']=='RGB'
    assert urlparse(z['url']).scheme=='https' and urlparse(z['url']).hostname=='data.fid-move.de'
    h=hashlib.sha256();n=0;tmp=dst.with_suffix('.part')
    try:
        with requests.get(z['url'],headers={'Accept-Encoding':'identity'},stream=True,timeout=(20,90)) as r:
            r.raise_for_status();assert urlparse(r.url).hostname=='data.fid-move.de'
            assert 'zip' in r.headers.get('Content-Type','').lower() and int(r.headers.get('Content-Length',0))==SIZE
            with tmp.open('wb') as f:
                next_log=128*1024*1024
                for chunk in r.iter_content(1024*1024):
                    if not chunk:continue
                    n+=len(chunk);assert n<=SIZE;h.update(chunk);f.write(chunk)
                    if n>=next_log:
                        print('RGB_DOWNLOAD',n,SIZE,flush=True);next_log+=128*1024*1024
        assert n==SIZE and h.hexdigest()==ARCHIVE_SHA
        tmp.replace(dst)
    finally:
        if tmp.exists():tmp.unlink()
    return dict(package=PACKAGE,resource=RESOURCE,license='CC0-1.0',bytes=n,archive_sha256=h.hexdigest(),
        metadata_modified=p['metadata_modified'],source_url=z['url'])

def inventory(infos):
    files=[i for i in infos if not i.is_dir()]
    assert len({i.filename for i in files})==len(files)
    assert all(not PurePosixPath(i.filename).is_absolute() and '..' not in PurePosixPath(i.filename).parts for i in files)
    imgs=[i for i in files if PurePosixPath(i.filename).suffix.lower() in ('.jpg','.jpeg','.png')]
    calib=[i for i in imgs if i.filename.startswith(CALIBRATION_PREFIX)]
    groups=defaultdict(list);unparsed=[]
    for i in imgs:
        if i.filename.startswith(CALIBRATION_PREFIX):continue
        p=PurePosixPath(i.filename);m=FRAME.fullmatch(p.stem)
        if not m:unparsed.append(i.filename);continue
        g=str(p.parent)+'/'+m[1]
        groups[g].append((int(m[2]),i.filename,i.file_size))
    stats=dict(images=len(imgs),calibration_path_candidates=len(calib),unparsed=len(unparsed),
        calibration_examples=[i.filename for i in calib[:3]],unparsed_examples=unparsed[:5],
        other_files=[i.filename for i in files if i not in imgs][:20],groups=[])
    eligible={}
    for g,rr in sorted(groups.items()):
        rr.sort()
        duplicate=len({r[0] for r in rr})!=len(rr)
        step=Counter(b[0]-a[0] for a,b in zip(rr,rr[1:]))
        mode,count=step.most_common(1)[0] if step else (0,0)
        runs=[];run=[]
        if not duplicate and mode>0 and count>=.8*max(1,len(rr)-1):
            for r in rr:
                if run and r[0]-run[-1][0]!=mode:runs.append(run);run=[]
                run.append(r)
            if run:runs.append(run)
        # Non-overlapping windows, chosen exclusively from names/order.
        cand=[v[k:k+WINDOW] for v in runs for k in range(0,len(v)-WINDOW+1,WINDOW)]
        if cand:eligible[g]=(mode,cand)
        stats['groups'].append(dict(group=g,frames=len(rr),first=rr[0][0],last=rr[-1][0],
            duplicate_index=duplicate,steps=step.most_common(6),longest_regular_run=max(map(len,runs),default=0),
            eligible_windows=len(cand),examples=[rr[0][1],rr[-1][1]]))
    return stats,eligible

def choose(stats,eligible):
    # First acquisition (run 48581508311) confirmed 178 images in the explicit
    # calibration ROS bag and 3501 in 24 named scene bags. This differs by one
    # from published prose. No pixels or model predictions were inspected.
    actual={v['group']:v['frames'] for v in stats['groups']}
    if stats['images']!=3679 or stats['calibration_path_candidates']!=178 or stats['unparsed'] or actual!=EXPECTED_GROUPS or len(eligible)<2:
        return []
    order=sorted(eligible,key=lambda g:digest([SALT,g]))
    pools={g:sorted(eligible[g][1],key=lambda v:digest([SALT,g,v[0][0]])) for g in order}
    out=[]
    while len(out)<MAX_WINDOWS and any(pools.values()):
        for g in order:
            if pools[g] and len(out)<MAX_WINDOWS:
                rr=pools[g].pop(0);out.append((g,eligible[g][0],rr))
    return out

def sequence_documents(z,windows):
    # Public acquisition metadata only. Record source timestamps/naming policy
    # separately from filename regularity; no label files or model outputs.
    out={};names=set(z.namelist())
    for group,step,rr in windows:
        parent=str(PurePosixPath(rr[0][1]).parent)+'/';docs=[]
        for name in sorted(v for v in names if v.startswith(parent) and v.endswith('.txt') and '/' not in v[len(parent):]):
            info=z.getinfo(name);assert info.file_size<=2*1024*1024
            raw=z.read(name);lines=raw.decode('utf-8-sig','replace').splitlines()
            row=dict(name=PurePosixPath(name).name,sha256=sha(raw),bytes=len(raw),lines=len(lines))
            # Include only short, public timestamp/naming metadata excerpts.
            if row['name'].startswith('config_') or row['name'].startswith('naming_policy_'):
                row['preview']=[l[:240] for l in lines[:12]]
            else:
                row['preview']=[l[:240] for l in lines[:4]]
                row['last']=[l[:240] for l in lines[-2:]]
                row['selected_index_matches']={str(idx):[l[:240] for l in lines if f'{idx:08d}' in l][:3] for idx,_,_ in rr}
            docs.append(row)
        out[group]=docs
    return out

def prepare(archive,root,inventory_file,source):
    with zipfile.ZipFile(archive) as z:
        stats,eligible=inventory(z.infolist());report=dict(source=source,**stats,status='LAYOUT_REVIEW_REQUIRED')
        windows=choose(stats,eligible);report['selected_windows']=len(windows)
        report['published_calibration_images']=179
        report['actual_calibration_images']=stats['calibration_path_candidates']
        report['calibration_count_discrepancy']=stats['calibration_path_candidates']-179
        report['sequence_documents']=sequence_documents(z,windows)
        write(inventory_file,report)
        print('RAILGOERL25_INVENTORY',json.dumps(report),flush=True)
        if not windows:return
        root.mkdir(parents=True,exist_ok=False);(root/'images').mkdir()
        rows=[];seen=set()
        for k,(g,step,rr) in enumerate(windows):
            shapes=set()
            for index,name,n in rr:
                assert 0<n<=20*1024*1024
                b=z.read(name);assert len(b)==n
                h=sha(b);assert h not in seen;seen.add(h)
                with Image.open(io.BytesIO(b)) as im:
                    assert im.format in ('JPEG','PNG');w,hh=im.size;assert w>0 and hh>0
                    fmt=im.format;im.verify()
                shapes.add((w,hh))
                ident=digest([source['archive_sha256'],name])
                filename='images/'+ident+('.jpg' if fmt=='JPEG' else '.png')
                (root/filename).write_bytes(b)
                rows.append(dict(id=ident,clip=k,source_group=g,source_index=index,index_step=step,
                    source_path=name,image=filename,sha256=h,width=w,height=hh))
            assert len(shapes)==1,'mixed native dimensions within clip'
        assert len(rows)==len(windows)*WINDOW
        manifest=dict(schema=1,source=source,sampling=SALT,window=WINDOW,frames=rows,
            scope='New RGB source, filename/index regularity only; confirm actual video provenance/cadence before scientific use. No automatic labels or detector outputs shown.')
        manifest['manifest_sha']=digest(manifest)
        write(root/'manifest.json',manifest)
        (root/'manifest.js').write_text('window.MANIFEST='+json.dumps(manifest,ensure_ascii=True)+';\n')
        shutil.copyfile(Path(__file__).with_name('railgoerl25_review.html'),root/'index.html')
        write(root/'labels_template.json',dict(schema=1,manifest_sha=manifest['manifest_sha'],reviewer='',frames=[
            dict(id=r['id'],sha256=r['sha256'],reviewed=False,boxes=[]) for r in rows]))
        report.update(status='SAMPLE_READY_CADENCE_UNVERIFIED',manifest_sha=manifest['manifest_sha'],frames=len(rows))
        write(inventory_file,report)
        print('RAILGOERL25_SAMPLE',len(rows),manifest['manifest_sha'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);a=p.parse_args()
    source=acquire(a.archive)
    prepare(a.archive,a.output,a.inventory,source)
if __name__=='__main__':main()
