"""Small, bounded byte-range audit of the official open MRSI ZIP archives.
Does not download full archives, bypass access controls, or export images/labels.
"""
import argparse,io,json,re,zipfile,hashlib
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import requests

DOI='10.5281/zenodo.5732905'
RECORD='https://zenodo.org/api/records/5732905'
LIMIT=64*1024*1024

class RangeZip(io.RawIOBase):
    def __init__(self,url):
        self.url=url;self.pos=0;self.received=0;self.session=requests.Session()
        self.session.headers.update({'Accept-Encoding':'identity','User-Agent':'railway-research-archive-audit/1.0'})
        self.cache={}
        # The response must genuinely implement range requests; otherwise stop.
        with self.session.get(url,headers={'Range':'bytes=0-0'},stream=True,timeout=(20,30)) as r:
            if r.status_code!=206:raise RuntimeError('range unavailable: HTTP '+str(r.status_code))
            m=re.fullmatch(r'bytes 0-0/(\d+)',r.headers.get('Content-Range',''))
            if not m:raise RuntimeError('invalid range header')
            self.size=int(m.group(1))
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=int(offset+(self.pos if whence==1 else self.size if whence==2 else 0))
        if self.pos<0:raise ValueError('negative seek')
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,max(0,self.size-self.pos))
        if not n:return b''
        start=self.pos;end=start+n-1;key=(start,end)
        if key in self.cache:a=self.cache[key]
        else:
            if self.received+n>LIMIT:raise RuntimeError('archive byte budget exceeded')
            with self.session.get(self.url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,60)) as r:
                if r.status_code!=206:raise RuntimeError(f'HTTP {r.status_code} instead of 206')
                if r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':raise RuntimeError('range mismatch')
                a=r.raw.read(n+1)
            if len(a)!=n:raise RuntimeError('truncated range')
            self.received+=n
            if n<=2*1024*1024:self.cache[key]=a
        self.pos+=len(a);return a

def audit(file):
    url=file['links'].get('content') or file['links'].get('self')
    if not url:raise RuntimeError('no public file URL')
    f=RangeZip(url);record=dict(name=file['key'],size=f.size)
    with zipfile.ZipFile(f) as z:
        names=[x for x in z.infolist() if not x.is_dir()];ext=Counter(Path(x.filename).suffix.lower() for x in names)
        record.update(files=len(names),extensions=dict(ext))
        imgs=[x.filename for x in names if Path(x.filename).suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}]
        lab=[x for x in names if Path(x.filename).suffix.lower() in {'.xml','.txt','.json','.csv'} and x.file_size<2_000_000]
        record['image_dirs']=[list(v) for v in Counter(str(PurePosixPath(x).parent) for x in imgs).most_common(100)]
        record['label_dirs']=[list(v) for v in Counter(str(PurePosixPath(x.filename).parent) for x in lab).most_common(100)]
        record['label_examples']=[x.filename for x in lab[:20]]
        # Inventory labels, not records of identifiable people. Sample schemas
        # only; names/classes and counts, no coordinates/images are exported.
        samples=[];seen=set()
        for x in lab:
            d=str(PurePosixPath(x.filename).parent)
            if d in seen:continue
            seen.add(d)
            if len(samples)>=40:break
            suf=Path(x.filename).suffix.lower()
            a=z.read(x).decode('utf-8-sig',errors='replace')
            s=dict(path=x.filename,format=suf)
            if suf=='.xml':
                import xml.etree.ElementTree as ET
                try:
                    root=ET.fromstring(a);s['root']=root.tag;s['classes']=sorted({n.text for n in root.findall('.//object/name') if n.text})
                    s['tags']=sorted({n.tag for n in root.iter()})
                except Exception:s['parse']='invalid_xml'
            elif suf=='.json':
                try:
                    obj=json.loads(a);s['type']=type(obj).__name__
                    if isinstance(obj,dict):s['keys']=list(obj)[:25]
                except Exception:s['parse']='invalid_json'
            else:s['field_count_first_line']=len(a.splitlines()[0].split()) if a.splitlines() else 0
            samples.append(s)
        record['schemas']=samples
        # Count filename-matched image/label pairs by modality/recording. Do
        # not infer person labels, continuity or complete annotation from names.
        bystem=defaultdict(list)
        for x in lab:bystem[Path(x.filename).stem].append(x.filename)
        matched=Counter()
        for x in imgs:
            if Path(x).stem in bystem:matched[str(PurePosixPath(x).parent)]+=1
        record['paired_names_by_image_dir']=[list(v) for v in matched.most_common(100)]
    record['range_bytes']=f.received;record['status']='LISTED'
    return record

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    s=dict(source=RECORD,scope='public metadata and byte-range ZIP inventory; no images or GT rows exported')
    try:
        r=requests.get(RECORD,timeout=30);r.raise_for_status();rec=r.json()
        s['license']=rec.get('metadata',{}).get('license')
        s['access']=rec.get('access',rec.get('metadata',{}).get('access_right'))
        # Confirm permissive academic access from declared license; not an
        # acceptance of click-through terms or restricted data on authors' behalf.
        lic=json.dumps(s['license']).lower()
        if not any(k in lic for k in ('cc-by','cc0','creativecommons.org')):
            s['status']='LICENSE_NOT_CONFIRMED';raise RuntimeError('license not confirmed')
        s['archives']=[]
        for f in rec.get('files',[]):
            if f['key'] not in ('Metro.zip','Freight Rail.zip'):continue
            try:a=audit(f)
            except Exception as e:a=dict(name=f['key'],status='UNAVAILABLE',error=type(e).__name__+': '+str(e)[:400])
            s['archives'].append(a)
            (out/'audit.json').write_text(json.dumps(s,indent=2,ensure_ascii=False))
        s['status']='LISTED' if any(a['status']=='LISTED' for a in s['archives']) else 'UNAVAILABLE'
    except Exception as e:
        s['error']=type(e).__name__+': '+str(e)[:400];s.setdefault('status','UNAVAILABLE')
    (out/'audit.json').write_text(json.dumps(s,indent=2,ensure_ascii=False));print('MRSI_AUDIT',json.dumps(s,ensure_ascii=True),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)
