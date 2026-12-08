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
        else:out['railgoerl24']['status']='METADATA_BLOCKED'
    except Exception as e:out['railgoerl24']['error']=type(e).__name__+': '+str(e)[:250]
    for name,url in [('authors_archive_page',ROD),('public_dataset_page',ROD_PUBLIC)]:
        try:out['rod'][name]=probe(url,0)[0]
        except Exception as e:out['rod'][name]={'error':type(e).__name__+': '+str(e)[:250]}
    out['rod']['status']='CANDIDATE_ONLY_NO_ARCHIVE_OR_PROVENANCE_VERIFICATION'
    Path('independent_source_metadata.json').write_text(json.dumps(out,indent=2,ensure_ascii=True)+'\n')
    print('INDEPENDENT_SOURCE_METADATA',json.dumps(out),flush=True)
if __name__=='__main__':main()
