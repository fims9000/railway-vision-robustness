"""Actual Freight Rail MRSI images, bounded extraction and group-disjoint evaluation.
No source images, coordinates, or annotations leave the temporary runner.
"""
import argparse,json,hashlib,time,re,io,zipfile,xml.etree.ElementTree as ET
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import requests,cv2,numpy as np,joblib
from audit_mrsi import RangeZip,RECORD
from run_motion import prepare,learn,evaluate,prefix,at,METHODS,BUDGETS,SHA
from run_visual import Detector

MAX_BYTES=640*1024*1024
MAX_GROUPS=12
CLIP_MAX=12
CLIP_MIN=5

class CachedZip(RangeZip):
    def __init__(self,url):
        super().__init__(url);self.blocks=[]
    def fetch(self,start,end):
        size=end-start
        assert 0<=start<end<=self.size
        if self.received+size>MAX_BYTES:raise RuntimeError('bounded transfer exceeded')
        with self.session.get(self.url,headers={'Range':f'bytes={start}-{end-1}'},stream=True,timeout=(20,90)) as r:
            if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{self.size}':raise RuntimeError(f'bad range HTTP {r.status_code}')
            a=r.raw.read(size+1)
        if len(a)!=size:raise RuntimeError('short range')
        self.received+=size;self.blocks.append((start,end,a));return a
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,max(0,self.size-self.pos))
        if not n:return b''
        start=self.pos;end=start+n
        for a,b,v in reversed(self.blocks):
            if a<=start and end<=b:
                self.pos=end;return v[start-a:end-a]
        v=self.fetch(start,end);self.pos=end;return v
    def prefetch(self,z,entries):
        # Exact local-entry boundaries from central directory offsets. Merge
        # nearby ranges; avoid any whole-archive GET or huge unselected gaps.
        allinfo=sorted(z.infolist(),key=lambda x:x.header_offset)
        ends={a.header_offset:b.header_offset for a,b in zip(allinfo,allinfo[1:])}
        ends[allinfo[-1].header_offset]=z.start_dir
        spans=sorted((x.header_offset,ends[x.header_offset]) for x in entries)
        merged=[]
        for a,b in spans:
            if merged and a<=merged[-1][1]+32768 and b-merged[-1][0]<=8*1024*1024:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
            else:merged.append((a,b))
        for a,b in merged:self.fetch(a,b)

def read_label(raw):
    root=ET.fromstring(raw);assert root.tag=='annotation'
    width=int(root.findtext('size/width'));height=int(root.findtext('size/height'))
    assert width>0 and height>0
    gt=[];classes=Counter()
    for obj in root.findall('object'):
        name=(obj.findtext('name') or '').strip().lower();classes[name]+=1
        if name not in {'person','people','pedestrian','human'}:continue
        q=obj.find('bndbox');assert q is not None
        a,b,c,d=[float(q.findtext(k)) for k in ('xmin','ymin','xmax','ymax')]
        # Explicit Pascal VOC 1-based inclusive convention.
        x=max(0,a-1);y=max(0,b-1);w=min(width,c)-x;h=min(height,d)-y
        assert np.isfinite([x,y,w,h]).all() and w>0 and h>0
        # Ambiguous plural/group labels and difficult objects are ignored.
        good=name!='people' and obj.findtext('difficult','0').strip()!='1'
        gt.append([0,0,x,y,w,h,int(good),1 if good else 2,1.])
    return np.asarray(gt,float).reshape(-1,9),classes,(width,height)

def hashkey(x):return hashlib.sha256(('mrsi-rail-v1:'+str(x)).encode()).hexdigest()

def select(z,f):
    infos={x.filename:x for x in z.infolist() if not x.is_dir()}
    labels=[x for x in infos.values() if '/Dataset_1/Obstacle/' in x.filename and '/label/' in x.filename and x.filename.lower().endswith('.xml')]
    f.prefetch(z,labels);records=[];classes=Counter();errors=[]
    for a in labels:
        stem=PurePosixPath(a.filename).stem;m=re.fullmatch(r'(.+)_([0-9]+)',stem)
        if not m:errors.append('filename');continue
        image=a.filename.replace('/label/','/image/')[:-4]+'.png'
        if image not in infos:errors.append('image_missing');continue
        try:g,cc,size=read_label(z.read(a))
        except Exception as e:errors.append(type(e).__name__);continue
        classes.update(cc);prefix=m.group(1);coarse='.'.join(prefix.split('_')[0].split('.')[:2])
        records.append(dict(path=image,source=str(PurePosixPath(image).parent)+'/'+prefix,group=coarse,index=int(m.group(2)),gt=g,size=size,positive=int((g[:,6]>0).sum()),ignored=int((g[:,6]<=0).sum())))
    groups=defaultdict(list)
    for r in records:groups[r['source']].append(r)
    options=defaultdict(lambda:{'positive':[],'negative':[]})
    for source,rr in groups.items():
        rr.sort(key=lambda r:r['index']);runs=[];run=[]
        for r in rr:
            if run and (r['index']!=run[-1]['index']+1 or r['size']!=run[-1]['size']):runs.append(run);run=[]
            run.append(r)
        if run:runs.append(run)
        for run in runs:
            if len(run)<CLIP_MIN:continue
            n=min(CLIP_MAX,len(run))
            # All non-overlapping candidate windows; selection uses only
            # ground-truth support strata and deterministic filename hash.
            for i in range(0,len(run)-CLIP_MIN+1,n):
                v=run[i:i+n]
                if len(v)<CLIP_MIN:continue
                pos=sum(r['positive'] for r in v);ignored=sum(r['ignored'] for r in v)
                if pos>=3:kind='positive'
                elif pos==0 and ignored==0:kind='negative'
                else:continue
                options[v[0]['group']][kind].append(v)
    # Choose up to 12 filename-prefix groups with positive support. Each gets
    # one positive window and, when available, one annotated negative window.
    eligible=sorted([g for g,v in options.items() if v['positive']],key=hashkey)
    chosen=eligible[:MAX_GROUPS]
    assert len(chosen)>=6,('insufficient disjoint positive filename-prefix groups',len(chosen))
    ntest=max(2,len(chosen)//3);ntune=max(2,len(chosen)//3)
    role={g:'test' if i<ntest else 'tune' if i<ntest+ntune else 'fit' for i,g in enumerate(chosen)}
    assert len(set(role.values()))==3
    clips=[]
    for g in chosen:
        for kind in ('positive','negative'):
            v=options[g][kind]
            if not v:continue
            rr=min(v,key=lambda x:hashkey(x[0]['source']+':'+str(x[0]['index'])))
            clips.append(dict(group=g,clip=g+'_'+kind,role=role[g],kind=kind,records=rr))
    audit=dict(annotation_files=len(labels),paired_valid=len(records),parse_errors=dict(Counter(errors)),class_counts=dict(classes),candidate_groups=len(options),positive_groups=len(eligible),chosen_groups=chosen,roles=role,clips=[dict(group=c['group'],clip=c['clip'],role=c['role'],kind=c['kind'],source=c['records'][0]['source'],first=c['records'][0]['index'],last=c['records'][-1]['index'],frames=len(c['records']),valid_persons=sum(r['positive'] for r in c['records']),ignored_persons=sum(r['ignored'] for r in c['records'])) for c in clips])
    return clips,audit,infos

class FixedSize:
    def __init__(self,det,size):self.det=det;self.size=size
    @property
    def seconds(self):return self.det.seconds
    def __call__(self,images,_):return self.det(images,self.size)

def main(out,weights):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    r=requests.get(RECORD,timeout=30);r.raise_for_status();rec=r.json();assert rec['metadata']['license']['id']=='cc-by-4.0'
    file=next(f for f in rec['files'] if f['key']=='Freight Rail.zip')
    f=CachedZip(file['links'].get('content') or file['links']['self'])
    with zipfile.ZipFile(f) as z:
        clips,audit,infos=select(z,f);audit.update(license='CC BY 4.0',source=RECORD,file_checksum=file.get('checksum'),archive_bytes=f.size)
        (out/'selection.json').write_text(json.dumps(audit,indent=2));print('RAIL_SELECTION',json.dumps(audit),flush=True)
        f.prefetch(z,[infos[r['path']] for c in clips for r in c['records']])
        detector=Detector(weights);data={896:[],1280:[]}
        for c in clips:
            images=[];labels=[]
            for r in c['records']:
                im=cv2.imdecode(np.frombuffer(z.read(r['path']),np.uint8),cv2.IMREAD_COLOR);assert im is not None
                assert (im.shape[1],im.shape[0])==r['size'],('annotation size mismatch',c['clip'])
                images.append(im);labels.append(r['gt'])
            for size in data:
                b=prepare(c['group'],c['clip'],c['role'],images,labels,FixedSize(detector,size))
                b['kind']=c['kind'];data[size].append(b)
                print('RAIL_CLIP',size,json.dumps({k:b[k] for k in ['scene','clip','role','kind','gt','base_tp','base_fp','raw_count','infer_seconds','post_seconds']}),flush=True)
        sha=hashlib.sha256(Path(weights).read_bytes()).hexdigest();assert sha==SHA
        summaries={}
        for size,d in data.items():
            try:
                models,meta=learn(d);s=evaluate(d,models)
                s.update(training=meta,weights_sha256=sha,detector_size=size,clips=[{k:b[k] for k in ['scene','clip','role','kind','gt','base_tp','base_fp','raw_count','infer_seconds','post_seconds']} for b in d])
                # All-proposal ceiling (reference-only) identifies missed
                # people for which no candidate exists even at .01 confidence.
                s['candidate_ceiling_tp']=sum(at(prefix(b,b['X'][:,0]),0)[0] for b in d if b['role']=='test')
                (out/f'rail_{size}.json').write_text(json.dumps(s,indent=2));joblib.dump(dict(models=models,policy=s['policy'],weights_sha256=sha,detector_size=size),out/f'model_{size}.joblib')
                print('RAIL_SUMMARY',json.dumps({k:v for k,v in s.items() if k!='per_clip'}),flush=True);summaries[str(size)]='COMPLETE'
            except Exception as e:
                msg=dict(status='FAILED',error=type(e).__name__+': '+str(e)[:800]);(out/f'rail_{size}_error.json').write_text(json.dumps(msg,indent=2));print('RAIL_ERROR',size,json.dumps(msg),flush=True);summaries[str(size)]=msg
        manifest=dict(status=summaries,range_bytes=f.received,seconds=time.monotonic()-start,scope='actual public MRSI Freight Rail annotated obstacle images, filename-prefix split; consecutive label indices but physical frame interval/recording independence unverified; stratified positive/negative windows; no general railway safety claim')
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('RAIL_MANIFEST',json.dumps(manifest),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--weights',default='yolov8n.pt');a=p.parse_args();main(a.output,a.weights)
