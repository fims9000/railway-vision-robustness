"""Lock MRSI consecutive annotated-index development clips before inference."""
import argparse,hashlib,json,re,zipfile
from collections import defaultdict
from pathlib import Path,PurePosixPath
from run_architecture_screen import source
from run_remaining_groups import inventory
from support_shards import atomic,digest

TUNE=('7.12','7.19','7.24','8.3')
EVAL=('7.11','7.28','7.31','8.6')
CLIP=12
MIN=4
PER_GROUP=3
ARCHIVE_BYTES=13067759513
CHECKSUM='md5:33e4bb6f6ee5b4ea3012ec3a178cad5c'

def windows(pairs):
    by=defaultdict(list)
    for p,i in pairs:
        m=re.fullmatch(r'(.+)_([0-9]+)',PurePosixPath(p).stem)
        assert m
        source=str(PurePosixPath(i).parent)+'/'+m.group(1)
        by[source].append((int(m.group(2)),p,i))
    out=[]
    for src,rows in sorted(by.items()):
        rows.sort();assert len({r[0] for r in rows})==len(rows)
        runs=[];cur=[]
        for r in rows:
            if cur and r[0]!=cur[-1][0]+1:runs.append(cur);cur=[]
            cur.append(r)
        if cur:runs.append(cur)
        for run in runs:
            for j in range(0,len(run),CLIP):
                q=run[j:j+CLIP]
                if len(q)>=MIN:out.append(dict(source=src,rows=q))
    return sorted(out,key=lambda r:digest(['fuzzy-temporal-v1',r['source'],r['rows'][0][0]]))

def build(z,checksum):
    assert checksum==CHECKSUM
    groups,info,errors=inventory(z,'F')
    out={};clips={}
    for g in TUNE+EVAL:
        available=windows(groups[g]);assert available,('no contiguous index run',g)
        chosen=available[:PER_GROUP]
        data=[]
        for c in chosen:
            rows=c['rows'];ids=[digest([p,i]) for _,p,i in rows]
            assert len(ids)==len(set(ids))
            assert all(b[0]==a[0]+1 for a,b in zip(rows,rows[1:]))
            data.append(dict(id=digest([g,c['source'],rows[0][0],rows[-1][0]]),indices=[v[0] for v in rows],ids=ids,frames=len(rows)))
        out[g]=dict(role='tune' if g in TUNE else 'challenge',eligible_windows=len(available),clips=data,frames=sum(v['frames'] for v in data))
        clips[g]=chosen
    ids=[i for v in out.values() for c in v['clips'] for i in c['ids']]
    assert len(set(ids))==len(ids)
    return dict(schema=1,checksum=checksum,archive_bytes=ARCHIVE_BYTES,groups=out,frames=len(ids),
        scope='MRSI public Freight Rail annotated consecutive indices; physical cadence and recording independence unverified; selected by filename hash only; prior inspected groups, development only.'),clips,info

def open_source(g,seconds):
    _,_,file,f=source('F:'+g,seconds)
    assert file['checksum']==CHECKSUM and f.size==ARCHIVE_BYTES
    return file,f

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    file,f=open_source(TUNE[0],240)
    try:
        with zipfile.ZipFile(f) as z:plan,_,_=build(z,file['checksum'])
        atomic(a.output,plan);print('TEMPORAL_PLAN',json.dumps({'sha':digest(plan),'frames':plan['frames'],'groups':{g:(v['role'],v['frames'],len(v['clips'])) for g,v in plan['groups'].items()}}),flush=True)
    finally:f.session.close()
