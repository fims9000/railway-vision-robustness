"""Metadata-only feasibility audit of public RAIL-BENCH.
Does not read any annotation contents, images, or hidden test labels.
No benchmark results or raw dataset files are exported.
"""
import argparse, csv, hashlib, io, json
from collections import Counter
from pathlib import Path
import requests

ROOT='https://www.mrt.kit.edu/railbench_data/'
OBJ=ROOT+'object_and_rail/'
def get_bounded(url,limit):
    with requests.get(url,stream=True,timeout=(15,35),headers={'User-Agent':'Academic railway perception metadata audit'}) as r:
        r.raise_for_status()
        assert int(r.headers.get('Content-Length') or 0)<=limit,'response exceeds budget'
        b=bytearray()
        for chunk in r.iter_content(16384):
            b.extend(chunk)
            assert len(b)<=limit,'response exceeds budget'
        assert b and not b.lstrip().lower().startswith((b'<!doctype html',b'<html')), 'HTML/access page'
        return bytes(b)

def csv_audit(raw):
    t=raw.decode('utf-8-sig')
    dialect=csv.Sniffer().sniff(t[:16384],delimiters=',;\t')
    reader=csv.DictReader(io.StringIO(t),dialect=dialect);rows=list(reader)
    assert rows and reader.fieldnames and all(None not in x for x in rows)
    # Only public source/split category distributions, not per-frame records.
    fields=reader.fieldnames
    counts={}
    for f in fields:
        name=f.lower()
        if any(s in name for s in ('split','set','source','dataset','sequence','scenario','domain','video','subset','partition')):
            if any(s in name for s in ('url','link','contact','email','path','file','image','name')):continue
            c=Counter((r.get(f) or '').strip() for r in rows)
            if len(c)<=100 and all(len(v)<100 and '@' not in v and '://' not in v for v in c):
                counts[f]=dict(c.most_common())
    # No prediction- or annotation-dependent selection. These are counts of
    # metadata mentions only, not a proof of independence.
    mentions={k:sum(k in ' '.join(str(v) for v in r.values()).lower() for r in rows) for k in ('osdar','mrsi','youtube','railsem','rawped')}
    return dict(sha256=hashlib.sha256(raw).hexdigest(),rows=len(rows),columns=fields,category_counts=counts,source_mentions=mentions)

def range_probe(url):
    # Never download the 22 GB archive if the host ignores HTTP Range.
    with requests.get(url,headers={'Range':'bytes=0-63','Accept-Encoding':'identity'},stream=True,timeout=(15,35)) as r:
        out=dict(status=r.status_code,content_range=r.headers.get('Content-Range'),content_length=r.headers.get('Content-Length'),content_type=r.headers.get('Content-Type'))
        if r.status_code==206:
            b=r.raw.read(64);out['zip_header']=b.startswith(b'PK\x03\x04');out['bytes_read']=len(b)
        else:out['bytes_read']=0;out['zip_header']=False
        return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=dict(source='RAIL-BENCH KIT official data',license='Academic/noncommercial use only; no redistribution; cite arXiv:2604.22507',metadata={},range={},scope='No image/label contents read; no hidden test use; metadata-only access feasibility')
    for key,url in [('source_overview',ROOT+'overview_datasets.csv'),('object_overview',OBJ+'data_overview.csv')]:
        try:result['metadata'][key]=csv_audit(get_bounded(url,2*1024*1024))
        except Exception as e:result['metadata'][key]={'error':type(e).__name__+': '+str(e)[:300]}
    for f in ('annotations.zip','images.zip'):
        try:result['range'][f]=range_probe(OBJ+f)
        except Exception as e:result['range'][f]={'error':type(e).__name__+': '+str(e)[:300]}
    result['status']='METADATA_AVAILABLE' if all('error' not in v for v in result['metadata'].values()) else 'BLOCKED_OR_PARTIAL'
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=True)+'\n')
    print('RAILBENCH_METADATA',json.dumps(result),flush=True)

if __name__=='__main__':main()
