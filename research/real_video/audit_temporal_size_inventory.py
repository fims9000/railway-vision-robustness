"""Inventory small-person annotated runs, without detector inference.
Freight labels and Metro JSON only. No raw image or embedded-image exports."""
import argparse,hashlib,json,re,time,zipfile
from collections import Counter,defaultdict
from pathlib import Path,PurePosixPath
from run_architecture_screen import source
from run_remaining_groups import inventory
from run_mrsi import read_label
from run_bounded_mrsi import parse_metro
from support_shards import atomic,digest

SIZE=1792
MAX_LABEL_COMPRESSED=160*1024*1024
MAX_PER_LABEL=12*1024*1024

def contiguous(rows):
    by=defaultdict(list)
    for q in rows:by[q['source_id']].append(q)
    result=[]
    for k,rr in sorted(by.items()):
        rr.sort(key=lambda q:q['index']);assert len({r['index'] for r in rr})==len(rr)
        run=[]
        for r in rr:
            if run and (r['index']!=run[-1]['index']+1 or r['size']!=run[-1]['size']):
                if len(run)>=4:result.append(run)
                run=[]
            run.append(r)
        if len(run)>=4:result.append(run)
    return result

def inventory_sizes(domain,out):
    _,_,file,f=source(domain+':dummy',1500)
    audit=dict(status='INCOMPLETE',domain=domain,checksum=file['checksum'],archive_bytes=f.size,groups={},skips=Counter(),bytes_compressed=0,
        scope='Label metadata only; numeric suffix continuity is not proof of physical cadence; Metro image dimensions not verified, embedded image bytes never decoded. Small means annotated person height<32 after nominal square 1792 letterbox. No selection using model outputs.')
    try:
        with zipfile.ZipFile(f) as z:
            gg,info,err=inventory(z,domain);audit['inventory_errors']=dict(err)
            for group,pairs in sorted(gg.items()):
                rows=[];stats=Counter(total_labels=len(pairs))
                # All eligible labels, stable order; no replacement on budget.
                for k in range(0,len(pairs),16):
                    ready=[]
                    for p,i in sorted(pairs)[k:k+16]:
                        q=info[p]
                        if q.file_size>MAX_PER_LABEL:
                            stats['oversized_labels']+=1;continue
                        if audit['bytes_compressed']+q.compress_size>MAX_LABEL_COMPRESSED:
                            raise RuntimeError('compressed label inventory cap')
                        audit['bytes_compressed']+=q.compress_size;ready.append((p,i))
                    if ready:f.prefetch(z,[info[p] for p,i in ready])
                    for p,i in ready:
                        b=z.read(p)
                        try:
                            if domain=='F':gt,_,size=read_label(b)
                            else:gt,_,size,_=parse_metro(b)
                            w,h=size;assert w>0 and h>0
                            valid=gt[(gt[:,6]>0)&(gt[:,7]==1)]
                            heights=valid[:,5]*min(SIZE/w,SIZE/h)
                            m=re.fullmatch(r'(.+)_([0-9]+)',PurePosixPath(p).stem);assert m
                            q=dict(id=digest([p,i]),source_id=digest([str(PurePosixPath(i).parent),m.group(1)]),index=int(m.group(2)),size=list(size),gt=len(valid),small=int((heights<32).sum()),medium=int(((heights>=32)&(heights<96)).sum()),large=int((heights>=96).sum()),
                                ignored=int((gt[:,6]<=0).sum()),label_sha=hashlib.sha256(b).hexdigest())
                            rows.append(q);stats.update(parsed=1,gt=q['gt'],small=q['small'],medium=q['medium'],large=q['large'],small_frames=int(q['small']>0),ignored=q['ignored'])
                        except (ValueError,AssertionError,KeyError,TypeError) as e:
                            stats['parse_errors']+=1
                    f.blocks.clear()
                runs=contiguous(rows)
                stats['contiguous_runs']=len(runs);stats['small_runs']=sum(sum(r['small'] for r in rr)>0 for rr in runs)
                stats['small_run_frames']=sum(len(rr) for rr in runs if sum(r['small'] for r in rr)>0)
                audit['groups'][group]=dict(stats=stats,small_runs=[dict(source_id=rr[0]['source_id'],frames=len(rr),gt=sum(r['gt'] for r in rr),small=sum(r['small'] for r in rr),ids=[r['id'] for r in rr],indices=[r['index'] for r in rr]) for rr in runs if sum(r['small'] for r in rr)>0])
                audit['range_bytes']=f.received;atomic(out,audit)
                print('SIZE_GROUP',domain,group,json.dumps(stats),flush=True)
        audit['status']='COMPLETE' if all(q['stats']['parsed']==q['stats']['total_labels'] for q in audit['groups'].values()) else 'COMPLETE_WITH_EXCLUSIONS'
    except Exception as e:
        audit['error']=type(e).__name__+': '+str(e)[:200];raise
    finally:
        audit['range_bytes']=f.received;atomic(out,audit);f.session.close()
    print('SIZE_INVENTORY',domain,audit['status'],len(audit['groups']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--domain',choices=('F','M'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();inventory_sizes(a.domain,a.output)
