"""Bounded acquisition feasibility: Metro annotated-index windows and public
RAIL-BENCH train frame-index continuity. No inference and no new final data.
Only aggregate label statistics/hashes; no raw data exported."""
import argparse, csv, hashlib, io, json, math, re, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from email.utils import parsedate_to_datetime
import requests

RECORD='https://zenodo.org/api/records/5732905'
CHECKSUM='md5:de7d0cb72f906de5bfe42137c335445d'
ARCHIVE_SIZE=8834447243
DATES=('20201106','20201112','20201113','20201120','20201224','20210115','20210226','20210305','20210313')
REMAINING=tuple(x for x in DATES if x!='20201106')
SIZE=1792
MAX_MEMBER=12*1024*1024
MAX_COMPRESSED=96*1024*1024
MAX_RANGE=160*1024*1024
WINDOW=12
MAX_WINDOWS=3
KIT='https://www.mrt.kit.edu/railbench_data/'
KIT_META_SHA='e8e08f270c3f1320bb0d69f40db148d5a94b8dc0072d3fd2b963b19606b354f6'
DEV_OSDAR=('2_station_berliner_tor_2.1','5_station_bergedorf_5.2','6_station_klein_flottbek_6.1','8_station_altona_8.3')
PERSON={'person','pedestrian','human'}
IGNORED={'people','crowd','person_group','group_of_people'}

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def atomic(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)

def bounded_get(url,limit):
    with requests.get(url,stream=True,timeout=(20,45),headers={'Accept-Encoding':'identity'}) as r:
        r.raise_for_status()
        assert int(r.headers.get('Content-Length') or 0)<=limit
        b=bytearray()
        for c in r.iter_content(16384):
            b.extend(c);assert len(b)<=limit
        return bytes(b)

class Ranges(io.RawIOBase):
    def __init__(self,url,size):
        self.url=url;self.size=size;self.pos=0;self.received=0
        self.session=requests.Session();self.blocks=[];self.deadline=time.monotonic()+900
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        p={0:0,1:self.pos,2:self.size}[whence]+offset
        if p<0:raise OSError('negative seek')
        self.pos=p;return p
    def fetch(self,a,b):
        n=b-a
        assert 0<=a<b<=self.size and self.received+n<=MAX_RANGE,'range budget'
        for attempt in range(2):
            left=self.deadline-time.monotonic()
            if left<5:raise TimeoutError('bounded acquisition deadline')
            with self.session.get(self.url,headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'},stream=True,timeout=(min(20,left),min(60,left))) as r:
                if r.status_code in (429,503):
                    try:delay=max(1,float(r.headers.get('Retry-After','60')))
                    except ValueError:
                        try:delay=max(1,parsedate_to_datetime(r.headers['Retry-After']).timestamp()-time.time())
                        except (ValueError,TypeError,KeyError):delay=60
                    if attempt or self.deadline-time.monotonic()<delay+5:raise RuntimeError('server deferred bounded request')
                else:
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b-1}/{self.size}':
                        raise RuntimeError(f'not an exact range: HTTP {r.status_code}')
                    v=r.raw.read(n+1);assert len(v)==n,'short range'
                    self.received+=n;return v
            time.sleep(delay)
        raise RuntimeError('range unavailable')
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=max(0,min(n,self.size-self.pos))
        if not n:return b''
        a=self.pos;b=a+n
        for x,y,v in reversed(self.blocks):
            if x<=a and b<=y:
                self.pos=b;return v[a-x:b-x]
        v=self.fetch(a,b);self.pos=b;return v
    def prefetch(self,z,entries):
        offsets=sorted(x.header_offset for x in z.infolist())
        assert len(set(offsets))==len(offsets)
        end=dict(zip(offsets,offsets[1:]+[z.start_dir]))
        spans=sorted((x.header_offset,end[x.header_offset]) for x in entries)
        merged=[]
        for a,b in spans:
            if merged and a<=merged[-1][1]+32768 and b-merged[-1][0]<=8*1024*1024:
                merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
            else:merged.append((a,b))
        self.blocks=[(a,b,self.fetch(a,b)) for a,b in merged]

def metro():
    r=json.loads(bounded_get(RECORD,2*1024*1024))
    lic=r['metadata']['license']['id'];assert lic=='cc-by-4.0'
    f=next(v for v in r['files'] if v['key']=='Metro.zip')
    assert f['checksum']==CHECKSUM and f['size']==ARCHIVE_SIZE
    return Ranges(f['links'].get('content') or f['links']['self'],f['size'])

def consecutive(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['source']].append(r)
    for s,rr in sorted(groups.items()):
        rr.sort(key=lambda r:r['index'])
        assert len({r['index'] for r in rr})==len(rr),'duplicate source index'
        run=[]
        for r in rr:
            if run and r['index']!=run[-1]['index']+1:
                yield run;run=[]
            run.append(r)
        if run:yield run

def inventory(z):
    infos={v.filename:v for v in z.infolist() if not v.is_dir()}
    rows=defaultdict(list);errors=Counter()
    for p,a in sorted(infos.items()):
        if '/Dataset_i/Visible/Obstacle/' not in p or '/label/' not in p or not p.endswith('.json'):continue
        m=re.fullmatch(r'(.+)_([0-9]+)',PurePosixPath(p).stem)
        if not m:errors['invalid_name']+=1;continue
        d=re.match(r'(20[0-9]{6})',m.group(1))
        if not d:errors['invalid_date']+=1;continue
        im=p.replace('/label/','/image/')[:-5]+'.png'
        if im not in infos:errors['missing_image']+=1;continue
        rows[d.group(1)].append(dict(id=digest([p,im]),source=digest([str(PurePosixPath(im).parent),m.group(1)]),index=int(m.group(2)),
            label=p,image=im,compressed=a.compress_size,uncompressed=a.file_size))
    return rows,infos,errors

def choose(rows):
    # Non-overlapping windows, chosen solely by path/sequence and ZIP metadata.
    by=defaultdict(list)
    for run in consecutive(rows):
        for k in range(0,len(run),WINDOW):
            v=run[k:k+WINDOW]
            if len(v)>=4:by[v[0]['source']].append(v)
    key=lambda v:digest(['metro-window-v2',v[0]['source'],v[0]['index'],len(v)])
    for s in by:by[s].sort(key=key)
    sources=sorted(by,key=lambda s:digest(['metro-window-v2',s]))
    order=[]
    while len(order)<MAX_WINDOWS and any(by.values()):
        for s in sources:
            if by[s] and len(order)<MAX_WINDOWS:order.append(by[s].pop(0))
    return order

def plan(z):
    rows,infos,err=inventory(z)
    assert set(rows)==set(DATES) and sum(map(len,rows.values()))==2030,dict(err)
    assert not err
    groups={};chosen={}
    for d in DATES:
        rr=rows[d]
        windows=choose(rr) if d in REMAINING else []
        report=[];chosen[d]=[];cost=0
        for w in windows:
            n=sum(r['compressed'] for r in w)
            reason=None
            if any(r['uncompressed']>MAX_MEMBER for r in w):reason='member_limit'
            elif cost+n>MAX_COMPRESSED:reason='compressed_budget'
            v=dict(source=w[0]['source'],ids=[r['id'] for r in w],indices=[r['index'] for r in w],compressed=n,reason=reason)
            report.append(v)
            if reason is None:cost+=n;chosen[d].append(w)
        groups[d]=dict(eligible=len(rr),sources=len({r['source'] for r in rr}),runs=sum(len(x)>=4 for x in consecutive(rr)),
            prior_complete_audit=(d=='20201106'),windows=report,selected=sum(len(w) for w in chosen[d]),compressed=cost)
    out=dict(schema=2,checksum=CHECKSUM,size=ARCHIVE_SIZE,groups=groups,
        scope='Previously inspected Metro development source; deterministic bounded label-only sample. Index adjacency is not verified physical cadence. No image inference.')
    return out,chosen,infos

def label_stats(raw):
    obj=json.loads(raw);w=int(obj['imageWidth']);h=int(obj['imageHeight'])
    assert w>0 and h>0
    q=Counter(frames=1)
    q['embedded']=int(bool(obj.get('imageData')))
    for s in obj['shapes']:
        name=str(s['label']).strip().lower()
        if name not in PERSON|IGNORED:continue
        p=s['points'];assert len(p)>=2 and all(len(a)==2 and all(math.isfinite(float(x)) for x in a) for a in p)
        x0=max(0,min(float(a[0]) for a in p));x1=min(w,max(float(a[0]) for a in p))
        y0=max(0,min(float(a[1]) for a in p));y1=min(h,max(float(a[1]) for a in p))
        assert x1>x0 and y1>y0
        if name in IGNORED:q['ignored']+=1;continue
        bh=y1-y0;scaled=bh*SIZE/max(w,h)
        q['gt']+=1
        q['native_lt32']+=int(bh<32)
        q['h1792_lt32']+=int(scaled<32)
        q['h1792_32_96']+=int(32<=scaled<96)
        q['h1792_ge96']+=int(scaled>=96)
    q['small_frame']=int(q['h1792_lt32']>0)
    q['native_small_frame']=int(q['native_lt32']>0)
    assert q['gt']==q['h1792_lt32']+q['h1792_32_96']+q['h1792_ge96']
    return [w,h],q

def audit_group(z,f,locked,group,out):
    p,windows,infos=plan(z);assert p==locked
    report=dict(status='INCOMPLETE',group=group,plan_sha=digest(p),selected=p['groups'][group]['selected'],windows=[],counts=Counter(),errors=[])
    try:
        for w in windows[group]:
            r=dict(source=w[0]['source'],rows=[],counts=Counter())
            report['windows'].append(r)
            for k in range(0,len(w),4):
                batch=w[k:k+4];f.prefetch(z,[infos[v['label']] for v in batch])
                for v in batch:
                    raw=z.read(v['label']) # zipfile verifies CRC
                    dims,q=label_stats(raw)
                    r['rows'].append(dict(id=v['id'],index=v['index'],size=dims,label_sha=hashlib.sha256(raw).hexdigest(),counts=q))
                    r['counts'].update(q);report['counts'].update(q)
                f.blocks.clear()
            r['stable_dimensions']=len({tuple(v['size']) for v in r['rows']})==1
            r['small_support']=bool(r['stable_dimensions'] and r['counts']['h1792_lt32'])
            atomic(out,report)
        assert sum(len(v['rows']) for v in report['windows'])==report['selected']
        report['status']='COMPLETE_SAMPLE'
    except Exception as e:
        report['errors'].append(type(e).__name__+': '+str(e)[:200])
        raise
    finally:
        report['range_bytes']=f.received;atomic(out,report)
    print('METRO_WINDOW_AUDIT',group,json.dumps(report['counts']),flush=True)

def railbench_indices(rows):
    # Public train metadata only. Never read OSDaR reserve images/annotations.
    out=defaultdict(lambda:dict(frames=0,invalid=0,unapproved_osdar23=0,runs=0,frames_in_runs=0,max_run=0))
    grouped=defaultdict(list)
    for r in rows:
        if r['split']!='train':continue
        name=r['original_dataset'];q=out[name];q['frames']+=1
        scene=r['original_scene'];camera=r['original_camera'];k=r['original_frame_id']
        if name=='OSDaR23' and scene not in DEV_OSDAR:
            q['unapproved_osdar23']+=1;continue
        if not scene or not re.fullmatch(r'[0-9]+',k or ''):
            q['invalid']+=1;continue
        grouped[(name,scene,camera)].append(int(k))
    for (name,scene,camera),ks in grouped.items():
        q=out[name];q['duplicate_indices']=q.get('duplicate_indices',0)+len(ks)-len(set(ks))
        if len(ks)!=len(set(ks)):continue
        run=[]
        def add():
            q['max_run']=max(q['max_run'],len(run))
            if len(run)>=4:q['runs']+=1;q['frames_in_runs']+=len(run)
        for k in sorted(ks):
            if run and k!=run[-1]+1:add();run=[]
            run.append(k)
        add()
    return dict(out)

def kit_audit(out):
    b=bounded_get(KIT+'object_and_rail/data_overview.csv',2*1024*1024)
    assert hashlib.sha256(b).hexdigest()==KIT_META_SHA
    t=b.decode('utf-8-sig');rows=list(csv.DictReader(io.StringIO(t),dialect=csv.Sniffer().sniff(t[:16384],delimiters=',;\t')))
    assert len(rows)==2500 and sum(r['split']=='train' for r in rows)==1500
    q=railbench_indices(rows)
    atomic(out,dict(status='COMPLETE_METADATA',source_sha=KIT_META_SHA,groups=q,
        scope='Numeric frame-index adjacency in public train metadata only; no annotations/images read; OSDaR23 exact nonsealed allowlist only; neither cadence nor data independence proven.'))
    print('RAILBENCH_INDEX_AUDIT',json.dumps(q),flush=True)

def summarize(plan_path,root,out):
    p=json.loads(plan_path.read_text());rs={}
    totals=Counter();clips=0;small=0
    for f in root.glob('**/result.json'):
        x=json.loads(f.read_text());g=x['group']
        assert g in REMAINING and g not in rs and x['plan_sha']==digest(p)
        assert x['status']=='COMPLETE_SAMPLE' and not x['errors']
        expected=[w for w in p['groups'][g]['windows'] if w['reason'] is None]
        assert len(expected)==len(x['windows'])
        counts=Counter()
        for a,b in zip(expected,x['windows']):
            assert a['source']==b['source'] and a['ids']==[r['id'] for r in b['rows']] and a['indices']==[r['index'] for r in b['rows']]
            c=Counter()
            for r in b['rows']:
                c.update(r['counts'])
            assert dict(c)==b['counts'];counts.update(c)
            clips+=1;small+=int(b['small_support'])
        assert dict(counts)==x['counts'] and counts['frames']==p['groups'][g]['selected']
        totals.update(counts);rs[g]=dict(counts=counts,windows=len(expected),eligible=p['groups'][g]['eligible'],range_bytes=x['range_bytes'])
    assert set(rs)==set(REMAINING)
    atomic(out,dict(status='COMPLETE_SAMPLE',plan_sha=digest(p),groups=rs,totals=totals,windows=clips,stable_small_windows=small,
        scope='Sample only, not a census of Metro. Prior completed 20201106 inventory excluded from new sample. No new final benchmark or confirmed video cadence.'))
    print('METRO_SAMPLE_SUMMARY',json.dumps(dict(totals=totals,windows=clips,stable_small_windows=small)),flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--mode',choices=('plan','group','kit','summary'),required=True)
    a.add_argument('--group',choices=REMAINING);a.add_argument('--plan',type=Path);a.add_argument('--root',type=Path)
    a.add_argument('--output',type=Path,required=True);p=a.parse_args()
    if p.mode=='kit':kit_audit(p.output);return
    if p.mode=='summary':summarize(p.plan,p.root,p.output);return
    f=metro()
    try:
        with zipfile.ZipFile(f) as z:
            if p.mode=='plan':
                q,_,_=plan(z);atomic(p.output,q);print('METRO_WINDOW_PLAN',json.dumps(q['groups']),flush=True)
            else:
                assert p.group and p.plan
                audit_group(z,f,json.loads(p.plan.read_text()),p.group,p.output)
    finally:f.session.close()
if __name__=='__main__':main()
