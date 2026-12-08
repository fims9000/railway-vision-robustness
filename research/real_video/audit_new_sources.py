"""Metadata-only feasibility for new independent railway datasets.

No images/annotations downloaded, no authentication, no bypass of access
restrictions. An accessible archive is not proof of usable labels/provenance.
"""
import json,hashlib
from pathlib import Path
from urllib.parse import urlparse
import requests

ID='0243de33-df91-47f0-a092-f3006e400c90'
CKAN='https://data.fid-move.de/api/3/action/package_show?id='+ID
ROD='https://drive.google.com/file/d/1MlW7wOsQHt1Mv-eHZ2_8fM318OZQjZNE/view'
ROD_PUBLIC='https://universe.roboflow.com/tarp-proj/obstacle-detection-t5lua'
HEADERS={'User-Agent':'Academic railway dataset metadata feasibility audit','Accept-Encoding':'identity'}

def probe(url,limit,parse_json=False):
    with requests.get(url,headers=HEADERS,stream=True,timeout=(15,35)) as r:
        out=dict(status=r.status_code,final_host=urlparse(r.url).hostname,content_type=r.headers.get('Content-Type'),content_length=r.headers.get('Content-Length'))
        if not parse_json:
            # Do not consume a dataset response.
            out['body_bytes_read']=0
            return out,None
        if r.status_code!=200 or 'json' not in (out['content_type'] or '').lower():return out,None
        if int(out['content_length'] or 0)>limit:raise ValueError('metadata exceeds limit')
        b=bytearray()
        for chunk in r.iter_content(16384):
            b.extend(chunk)
            if len(b)>limit:raise ValueError('metadata exceeds limit')
        out['body_bytes_read']=len(b);out['sha256']=hashlib.sha256(b).hexdigest()
        return out,json.loads(b)

def archive_probe(url):
    # Only the official published resource, after verifying license.
    assert urlparse(url).scheme=='https' and urlparse(url).hostname=='download.data.fid-move.de'
    with requests.get(url,headers=dict(HEADERS,Range='bytes=0-31'),stream=True,timeout=(15,35)) as r:
        out=dict(status=r.status_code,final_host=urlparse(r.url).hostname,content_range=r.headers.get('Content-Range'),content_length=r.headers.get('Content-Length'),content_type=r.headers.get('Content-Type'),body_bytes_read=0)
        if r.status_code==206:
            assert (out['content_range'] or '').startswith('bytes 0-31/')
            b=r.raw.read(32)
            out['body_bytes_read']=len(b)
            out['seven_zip_magic']=b.startswith(bytes.fromhex('377abcaf271c'))
        return out

def rod_layout(url,size):
    """Read central directory of the author's public ZIP, not images/labels."""
    import io,zipfile
    from collections import Counter
    from pathlib import PurePosixPath
    class Reader(io.RawIOBase):
        def __init__(self):
            self.pos=0;self.received=0;self.session=requests.Session()
        def seekable(self):return True
        def readable(self):return True
        def tell(self):return self.pos
        def seek(self,offset,whence=0):
            p={0:0,1:self.pos,2:size}[whence]+offset
            if p<0:raise OSError('negative seek')
            self.pos=p;return p
        def read(self,n=-1):
            if n<0:n=size-self.pos
            n=max(0,min(n,size-self.pos))
            if not n:return b''
            a=self.pos;b=a+n
            assert self.received+n<=4*1024*1024,'metadata range budget'
            with self.session.get(url,headers=dict(HEADERS,Range=f'bytes={a}-{b-1}'),stream=True,timeout=(15,35)) as r:
                assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {a}-{b-1}/{size}'
                buf=r.raw.read(n+1);assert len(buf)==n
            self.received+=n;self.pos=b;return buf
    f=Reader()
    try:
        with zipfile.ZipFile(f) as z:
            infos=[i for i in z.infolist() if not i.is_dir()]
            assert len({i.filename for i in infos})==len(infos)
            assert all(not PurePosixPath(i.filename).is_absolute() and '..' not in PurePosixPath(i.filename).parts for i in infos)
            layout=Counter();ext=Counter();images=set();labels=set();semantic=0;docs=[]
            for i in infos:
                p=PurePosixPath(i.filename);parts=p.parts;lower=[v.lower() for v in parts]
                suffix=p.suffix.lower();ext[suffix]+=1
                layout['/'.join(parts[:-1])]+=1
                for folder,ids,extensions in [('images',images,{'.jpg','.jpeg','.png','.bmp'}),('labels',labels,{'.txt'})]:
                    if folder in lower and suffix in extensions:
                        k=lower.index(folder);ids.add(tuple(parts[k+1:-1])+(p.stem,))
                if 'semantic_labels' in lower:semantic+=1
                if p.name.lower().startswith(('license','licence','readme','copying','terms')) or p.name.lower() in ('data.yaml','dataset.yaml','classes.txt'):
                    docs.append(dict(name=p.name,size=i.file_size))
            return dict(entries=len(infos),extensions=dict(ext),directory_counts=dict(layout),image_keys=len(images),
                label_keys=len(labels),paired_image_label_keys=len(images&labels),semantic_entries=semantic,
                documentation=docs,received_bytes=f.received,scope='ZIP central directory only; label contents, provenance, completeness and reuse license not verified.')
    finally:f.session.close()

def main():
    out=dict(scope='Public metadata access only; no images or labels read, no access bypass, no evaluation.',railgoerl24={},rod={})
    try:
        p,x=probe(CKAN,2*1024*1024,True);out['railgoerl24']['access']=p
        if x and x.get('success'):
            d=x['result']
            assert d['id']==ID
            out['railgoerl24']['metadata']={k:d.get(k) for k in ('id','title','license_id','license_title','license_url')}
            out['railgoerl24']['resources']=[{k:v.get(k) for k in ('id','name','format','size','mimetype','url_type')}|{'host':urlparse(v.get('url') or '').hostname} for v in d.get('resources',[])]
            out['railgoerl24']['status']='METADATA_AVAILABLE'
            rgb=[v for v in d.get('resources',[]) if v.get('id')=='ec69888c-ead3-4486-98d2-b1908e3dcbaa']
            assert len(rgb)==1 and rgb[0]['name']=='Annotated RGB data'
            assert d['license_id']=='CC0 1.0'
            out['railgoerl24']['archive_probe']=archive_probe(rgb[0]['url'])

        else:out['railgoerl24']['status']='METADATA_BLOCKED'
    except Exception as e:out['railgoerl24']['error']=type(e).__name__+': '+str(e)[:250]
    for name,url in [('authors_archive_page',ROD),('public_dataset_page',ROD_PUBLIC)]:
        try:out['rod'][name]=probe(url,0)[0]
        except Exception as e:out['rod'][name]={'error':type(e).__name__+': '+str(e)[:250]}
    out['rod']['status']='CANDIDATE_ONLY_NO_ARCHIVE_OR_PROVENANCE_VERIFICATION'
    out['railsafety']={'repo':'https://github.com/wwwyilei/RailSafety','commit':'a475df7c955a9158711183a817834c9091227ff9',
        'annotation_path':'annotations/instances_default_updated.json','repository_license':None,
        'scope':'Public dataset link published in author README; no license or source-video independence confirmed.'}
    # Use only the authors' normal published links, without login or access bypass.
    links={'dataset_page':'https://tuenl-my.sharepoint.com/:f:/g/personal/w_y_l_wang_student_tue_nl/EuPBA71o3UhOn8bQTCEtVO0BqZY1kuIGNqSvKsGcrvV1qg?e=RUmxyQ'}
    for key,url in links.items():
        try:out['railsafety'][key]=probe(url,0)[0]
        except Exception as e:out['railsafety'][key]={'error':type(e).__name__+': '+str(e)[:250]}
    out['rawped']={'doi':'10.1109/TVT.2020.2983825','record':'https://zenodo.org/records/3741742','status':'RESTRICTED_REQUEST_AUTHOR_ACCESS'}
    # Standard public Drive download endpoint; bounded header probe only.
    try:
        url='https://drive.usercontent.google.com/download?id=1MlW7wOsQHt1Mv-eHZ2_8fM318OZQjZNE&export=download&confirm=t'
        with requests.get(url,headers=dict(HEADERS,Range='bytes=0-31'),stream=True,timeout=(15,35)) as r:
            v=dict(status=r.status_code,final_host=urlparse(r.url).hostname,content_range=r.headers.get('Content-Range'),content_type=r.headers.get('Content-Type'),content_length=r.headers.get('Content-Length'),body_bytes_read=0)
            if r.status_code==206 and (v['content_range'] or '').startswith('bytes 0-31/'):
                b=r.raw.read(32);v['body_bytes_read']=len(b)
                v['archive_signature']=('ZIP' if b.startswith(b'PK') else '7z' if b.startswith(bytes.fromhex('377abcaf271c')) else 'RAR' if b.startswith(b'Rar!') else 'unverified')
            out['rod']['download_header']=v
        if v.get('archive_signature')=='ZIP':out['rod']['layout']=rod_layout(url,int(v['content_range'].split('/')[-1]))
    except Exception as e:out['rod']['download_header']={'error':type(e).__name__+': '+str(e)[:250]}
    Path('independent_source_metadata.json').write_text(json.dumps(out,indent=2,ensure_ascii=True)+'\n')
    print('INDEPENDENT_SOURCE_METADATA',json.dumps(out),flush=True)
if __name__=='__main__':main()
