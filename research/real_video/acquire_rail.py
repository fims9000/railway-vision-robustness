"""Independent public RailGoerl24 acquisition audit. Never opens sealed B7 data.
Only aggregate inventory and annotation-schema descriptors are exported."""
import argparse,json,subprocess,hashlib,time,re,shutil,urllib.request
from pathlib import Path
DOI='10.57806/4d2fpj1y'
URL='https://download.data.fid-move.de/dzsf/railgoerl24/Annotated_RGB_data.7z'
EXPECTED=4055218180
def run(out,scratch):
    out.mkdir(parents=True,exist_ok=True);scratch.mkdir(parents=True,exist_ok=True)
    record=dict(source=URL,doi=DOI,expected_bytes=EXPECTED,scope='separate exploratory real-image acquisition; B7 and previous data freeze unchanged',status='NOT_STARTED')
    def save():
        (out/'audit.json').write_text(json.dumps(record,indent=2));print('RAIL_AUDIT',json.dumps(record),flush=True)
    p=scratch/'Annotated_RGB_data.7z'
    try:
        # Confirm upstream licence independently. Do not accept new terms on behalf of authors.
        with urllib.request.urlopen('https://api.datacite.org/dois/'+DOI,timeout=25) as r:
            attr=json.load(r)['data']['attributes']
        rights=attr.get('rightsList',[]);record['rights']=rights
        if not any('cc0' in json.dumps(x).lower() or 'publicdomain/zero' in json.dumps(x).lower() for x in rights):
            record['status']='LICENSE_NOT_CONFIRMED';save();return
        record['status']='DOWNLOADING';save()
        # Prior archive attempts were non-resumable. Never use partial bytes as data.
        assert shutil.disk_usage(scratch).free>EXPECTED+1024**3
        result=subprocess.run(['curl','--fail','--location','--connect-timeout','20','--max-time','720','--silent','--show-error',URL,'-o',str(p)])
        record['curl_exit']=result.returncode;record['received_bytes']=p.stat().st_size if p.exists() else 0
        if result.returncode or record['received_bytes']!=EXPECTED:
            record['status']='TRANSPORT_INCOMPLETE';save();return
        with p.open('rb') as f:record['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
        listing=subprocess.run(['7z','l','-slt',str(p)],capture_output=True,text=True,timeout=120)
        if listing.returncode:
            record['status']='ARCHIVE_LIST_FAILED';record['7z_exit']=listing.returncode;save();return
        entries=[];active=False;cur={}
        for line in listing.stdout.splitlines():
            if line.startswith('----------'):active=True;continue
            if not active:continue
            if not line.strip():
                if 'Path' in cur:entries.append(cur)
                cur={}
            elif ' = ' in line:
                k,v=line.split(' = ',1);cur[k]=v
        if 'Path' in cur:entries.append(cur)
        files=[x for x in entries if x.get('Folder','-')!='+' and not x.get('Attributes','').startswith('D')]
        from collections import Counter
        suffix=Counter(Path(x['Path']).suffix.lower() for x in files)
        ann=[x for x in files if Path(x['Path']).suffix.lower() in {'.xml','.json','.csv','.txt','.yaml','.yml'}]
        images=[x for x in files if Path(x['Path']).suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}]
        record.update(status='ARCHIVE_VERIFIED_LISTED',files=len(files),extensions=dict(suffix),image_count=len(images),annotation_count=len(ann),archive_solid=any(line=='Solid = +' for line in listing.stdout.splitlines()),annotation_paths=[x['Path'] for x in ann[:40]],image_path_examples=[x['Path'] for x in images[:10]],image_parent_count=len({str(Path(x['Path']).parent) for x in images}))
        # Extract up to three SMALL annotation files to inspect format only.
        schemas=[]
        for x in ann[:30]:
            if len(schemas)>=3:break
            if int(x.get('Size','0'))>2_000_000:continue
            r=subprocess.run(['7z','x','-so',str(p),x['Path']],capture_output=True,timeout=90)
            if r.returncode:continue
            raw=r.stdout.decode('utf-8-sig',errors='replace');suf=Path(x['Path']).suffix.lower()
            info=dict(path=x['Path'],suffix=suf,bytes=len(r.stdout))
            if suf=='.json':
                try:
                    v=json.loads(raw)
                    info['root_type']=type(v).__name__;info['keys']=list(v)[:20] if isinstance(v,dict) else list(v[0])[:20] if v and isinstance(v[0],dict) else []
                    if isinstance(v,dict):info['list_schemas']={k:dict(length=len(z),item_keys=list(z[0])[:20] if z and isinstance(z[0],dict) else []) for k,z in v.items() if isinstance(z,list)}
                except ValueError:info['parse']='invalid_json'
            elif suf=='.xml':
                import xml.etree.ElementTree as ET
                try:
                    root=ET.fromstring(raw);info['root']=root.tag;info['child_tags']=sorted({n.tag for n in root});info['attribute_keys']=sorted({k for n in root.iter() for k in n.attrib})
                except ET.ParseError:info['parse']='invalid_xml'
            elif suf=='.csv':info['header']=raw.splitlines()[0][:300] if raw else ''
            else:info['lines']=len(raw.splitlines());info['first_line_field_count']=len(raw.splitlines()[0].split()) if raw.splitlines() else 0
            schemas.append(info)
        record['annotation_schemas']=schemas;save()
    except Exception as e:
        record['status']='ACQUISITION_ERROR';record['error']=type(e).__name__+': '+str(e)[:400];save()
    finally:p.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);a=p.parse_args();run(a.output,a.scratch)
