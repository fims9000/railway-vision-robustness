"""Public source feasibility only: no hidden labels, no login, no bypass.
Download pinned public RailEye3D annotation archive for internal aggregate audit;
probe only official public FID-move metadata and published download links.
Never export frames, annotation rows, access tokens, or HTML bodies.
"""
import argparse, csv, hashlib, io, json, re, zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import PurePosixPath,Path
from urllib.parse import urlparse,urljoin
import requests

CKAN='https://data.fid-move.de/api/3/action/'
RAIL24='0243de33-df91-47f0-a092-f3006e400c90'
EYE_REF='ce1b2cf8434712a28c1fc2757724687c52844cd6'
EYE_URL='https://codeload.github.com/raileye3d/raileye3d_dataset/zip/'+EYE_REF
SEQ=('00-00','01-00','01-01','02-00','03-00','03-01','04-00','04-01','06-00','06-01')
ARCHIVE_CAP=16*1024*1024
HTML_CAP=256*1024
HEADERS={'User-Agent':'Academic railway dataset availability check','Accept-Encoding':'identity'}

def write(path,obj):
    tmp=Path(path).with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def sha(b):return hashlib.sha256(b).hexdigest()
def git_sha(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def bounded(response,n):
    if int(response.headers.get('Content-Length') or 0)>n:raise ValueError('response exceeds byte cap')
    out=bytearray()
    for chunk in response.iter_content(16384):
        out.extend(chunk)
        if len(out)>n:raise ValueError('response exceeds byte cap')
    return bytes(out)

def metadata(action,params):
    with requests.get(CKAN+action,params=params,headers=HEADERS,stream=True,timeout=(15,35)) as r:
        out=dict(status=r.status_code,host=urlparse(r.url).hostname,content_type=r.headers.get('Content-Type'))
        if r.status_code!=200 or 'json' not in (out['content_type'] or '').lower():return out,None
        raw=bounded(r,4*1024*1024);out['bytes']=len(raw);out['sha256']=sha(raw)
        j=json.loads(raw)
        return out,j.get('result') if j.get('success') else None

class Page(HTMLParser):
    def __init__(self):
        super().__init__();self.title=[];self.in_title=False;self.links=[];self.has_form=False;self.has_password=False;self.text=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='title':self.in_title=True
        if tag=='a' and a.get('href'):self.links.append(a['href'])
        if tag=='form':self.has_form=True
        if tag=='input' and a.get('type','').lower()=='password':self.has_password=True
    def handle_endtag(self,tag):
        if tag=='title':self.in_title=False
    def handle_data(self,d):
        if self.in_title:self.title.append(d)
        if d.strip():self.text.append(d.strip())

def archive_magic(b):
    if b.startswith(b'7z\xbc\xaf\x27\x1c'):return '7z'
    if b.startswith(b'PK\x03\x04') or b.startswith(b'PK\x05\x06'):return 'zip'
    if b.startswith(b'\x1f\x8b'):return 'gzip'
    if b.startswith(b'\xff\xd8\xff'):return 'jpeg'
    return None

def public_resource(url,follow=True):
    u=urlparse(url)
    assert u.scheme=='https' and u.hostname in ('data.fid-move.de','download.data.fid-move.de')
    with requests.get(url,headers=dict(HEADERS,Range='bytes=0-31'),stream=True,timeout=(15,35)) as r:
        out=dict(status=r.status_code,host=urlparse(r.url).hostname,content_type=r.headers.get('Content-Type'),
            content_length=r.headers.get('Content-Length'),content_range=r.headers.get('Content-Range'))
        # No credentials or access circumvention. Only normal official resources.
        if r.status_code not in (200,206):return out
        typ=(out['content_type'] or '').lower()
        if 'html' not in typ:
            b=r.raw.read(32);out['prefix_bytes']=len(b);out['magic']=archive_magic(b)
            return out
        data=bounded(r,HTML_CAP);page=Page();page.feed(data.decode('utf-8','replace'))
        text=' '.join(page.text).lower()
        # Do not export arbitrary page text, query strings, login forms or raw links.
        signals=[s for s in ('captcha','access denied','forbidden','sign in','log in','login','password','accept terms','terms of use','request access','not found','service unavailable') if s in text]
        out.update(html_bytes=len(data),html_sha256=sha(data),form=page.has_form,password_field=page.has_password,access_signals=signals)
        eligible=[]
        for href in page.links:
            target=urljoin(r.url,href);v=urlparse(target)
            if v.scheme=='https' and v.hostname in ('data.fid-move.de','download.data.fid-move.de') and v.path.lower().endswith(('.zip','.7z','.tar.gz','.jpg','.jpeg')) and target!=r.url:
                eligible.append(target)
        eligible=list(dict.fromkeys(eligible));out['explicit_archive_links']=len(eligible)
        if follow and not signals and not page.has_password and len(eligible)==1:
            # Follow only one normal public link expressly present on the page.
            out['published_link_probe']=public_resource(eligible[0],False)
        return out

def package(d,probe):
    out={k:d.get(k) for k in ('id','name','title','license_id','license_title','metadata_modified')}
    out['description']=str(d.get('notes',''))[:3000]
    out['resources']=[]
    for r in d.get('resources',[]):
        u=urlparse(r.get('url') or '')
        item={k:r.get(k) for k in ('id','name','format','mimetype','size','description')}
        item['host']=u.hostname
        s=' '.join(str(item.get(k) or '') for k in ('name','format','description','mimetype')).lower()
        # Probe one relevant official resource header; no lidar-only archive downloads.
        relevant=any(x in s for x in ('rgb','annotation','label','camera','jpg','jpeg','image'))
        if probe and relevant and u.scheme=='https' and u.hostname in ('data.fid-move.de','download.data.fid-move.de') and len([i for i in out['resources'] if 'probe' in i])<4:
            try:item['probe']=public_resource(r['url'])
            except Exception as e:item['probe']={'error':type(e).__name__}
        out['resources'].append(item)
    return out

def fid():
    out={}
    a,d=metadata('package_show',{'id':RAIL24})
    out['railgoerl24']=dict(access=a)
    if d:
        assert d['id']==RAIL24
        out['railgoerl24']['package']=package(d,True)
    for name in ('railgoerl25','osdar26'):
        a,d=metadata('package_search',{'q':name,'rows':20})
        out[name]=dict(access=a,packages=[])
        if d:
            out[name]['count']=d['count']
            for p in d['results']:
                t=(str(p.get('name',''))+' '+str(p.get('title',''))).lower()
                if name in t:out[name]['packages'].append(package(p,name=='railgoerl25'))
    return out

def mot_rows(raw):
    rows=[]
    for v in csv.reader(io.StringIO(raw.decode('utf-8'))):
        if not v:continue
        assert len(v)==10
        a=[int(x) for x in v]
        assert a[0]>=0 and a[1]>=0 and a[2]>=0 and a[3]>=0 and a[4]>0 and a[5]>0 and a[6:]==[1,-1,-1,-1]
        rows.append(a)
    assert len({(v[0],v[1]) for v in rows})==len(rows)
    return rows

def unified_rows(raw,index):
    out=[]
    for v in csv.reader(io.StringIO(raw.decode('utf-8'))):
        if not v:continue
        assert len(v)==6
        x,y,X,Y=map(int,v[:4]);ident=int(v[5])
        assert x>=0 and y>=0 and X>x and Y>y and ident>=0
        out.append((index,ident,x,y,X-x,Y-y,v[4]))
    assert len({(v[0],v[1]) for v in out})==len(out)
    return out

def eye_audit(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos=[i for i in z.infolist() if not i.is_dir()]
        assert len({i.filename for i in infos})==len(infos)
        assert all(not PurePosixPath(i.filename).is_absolute() and '..' not in PurePosixPath(i.filename).parts for i in infos)
        assert sum(i.file_size for i in infos)<=64*1024*1024
        roots={PurePosixPath(i.filename).parts[0] for i in infos};assert len(roots)==1
        root=next(iter(roots))+'/'
        names={i.filename for i in infos}
        lic=z.read(root+'LICENCE').decode();assert 'non-commercial' in lic and 'do not distribute' in lic
        out=[]
        for k in SEQ:
            seq='red-'+k+'-front-left'
            m=z.read(root+'anno/mot/'+seq+'.gt');rows=mot_rows(m)
            prefix=root+'anno/unified/bboxes/'+seq+'/'
            files=sorted(p for p in names if p.startswith(prefix) and p.endswith('.csv'))
            ids=[int(PurePosixPath(p).stem) for p in files]
            assert ids==sorted(set(ids))
            u=[r for p,i in zip(files,ids) for r in unified_rows(z.read(p),i)]
            keys=lambda rr:Counter(tuple(r[:6]) for r in rr)
            assert keys(rows)==keys(u),('MOT/unified mismatch',seq)
            cls=Counter(r[-1] for r in u)
            sizes=Counter('lt32' if r[5]<32 else '32_96' if r[5]<96 else 'ge96' for r in rows)
            positive={r[0] for r in rows};assert positive<=set(ids)
            steps=Counter(b-a for a,b in zip(ids,ids[1:]))
            run=best=1
            for a,b in zip(ids,ids[1:]):
                run=run+1 if b-a==15 else 1;best=max(best,run)
            out.append(dict(sequence=seq,station=k[:2],gt_blob_sha=git_sha(m),gt_sha256=sha(m),csv_frames=len(ids),
                positive_frames=len(positive),empty_csv_frames=len(set(ids)-positive),boxes=len(rows),
                classes=dict(cls),sizes_native=dict(sizes),steps=dict(steps),longest_stride15=best,
                max_right=max(r[2]+r[4] for r in rows),max_bottom=max(r[3]+r[5] for r in rows)))
        return dict(status='ANNOTATIONS_VERIFIED_IMAGES_BY_REQUEST',source_commit=EYE_REF,archive_sha256=sha(raw),
            license_sha256=sha(lic.encode()),sequences=out,
            totals=dict(sequences=len(out),stations=len({v['station'] for v in out}),frames=sum(v['csv_frames'] for v in out),
                boxes=sum(v['boxes'] for v in out),classes=dict(sum((Counter(v['classes']) for v in out),Counter())),
                sizes_native=dict(sum((Counter(v['sizes_native']) for v in out),Counter()))),
            scope='Annotation-only inventory, no image dimensions/cadence verification or inference. Do not treat all classes as persons without checking class semantics. No data redistribution.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=dict(scope='Official public metadata and permitted annotation-only inventory; no new model performance results.')
    try:out['fid']=fid()
    except Exception as e:out['fid']={'error':type(e).__name__}
    write(a.output,out)
    try:
        with requests.get(EYE_URL,headers=HEADERS,stream=True,timeout=(15,35)) as r:
            r.raise_for_status();raw=bounded(r,ARCHIVE_CAP)
        out['raileye3d']=eye_audit(raw)
    except Exception as e:out['raileye3d']={'status':'AUDIT_FAILED','error':type(e).__name__,'reason':str(e)[:180] if isinstance(e,AssertionError) else None}
    write(a.output,out)
    print('FRESH_RAIL_SOURCE_AUDIT',json.dumps(out,ensure_ascii=True),flush=True)
if __name__=='__main__':main()
