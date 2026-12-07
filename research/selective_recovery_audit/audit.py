"""Audit MOT/unified annotation alignment without publishing any rows."""
import sys,csv,json
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1]);out=Path(sys.argv[2]);sequences=[]
for mot in sorted((root/'anno'/'mot').glob('*.gt')):
    c=Counter();u=Counter();classes=Counter();mframes=set();uframes=set()
    with mot.open() as f:
        for r in csv.reader(f):
            if not r:continue
            t,i,x,y,w,h=map(int,r[:6]);assert w>0 and h>0
            c[t,i,x,y,x+w,y+h]+=1;mframes.add(t)
    for p in (root/'anno'/'unified'/'bboxes'/mot.stem).glob('*.csv'):
        t=int(p.stem);uframes.add(t)
        with p.open() as f:
            for r in csv.reader(f):
                if not r:continue
                x,y,x2,y2=map(int,r[:4]);i=int(r[5]);classes[r[4]]+=1;u[t,i,x,y,x2,y2]+=1
    sequences.append(dict(sequence=mot.stem,station=mot.stem.split('-')[1],mot_boxes=sum(c.values()),mot_frames=len(mframes),unified_frames=len(uframes),unified_boxes=sum(u.values()),labels=dict(classes),unmatched_mot=sum((c-u).values()),unmatched_unified=sum((u-c).values()),duplicate_mot=sum(v-1 for v in c.values() if v>1)))
s=dict(sequences=sequences,total_boxes=sum(x['mot_boxes'] for x in sequences),total_frames=sum(x['mot_frames'] for x in sequences),classes=dict(sum((Counter(x['labels']) for x in sequences),Counter())))
out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
