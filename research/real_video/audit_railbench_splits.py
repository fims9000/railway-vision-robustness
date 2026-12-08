"""Public source provenance and split inventory, without image/label reads."""
import csv,io,json,re,hashlib
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlparse
from audit_railbench_source import ROOT,OBJ,get_bounded
def rows(b):
    t=b.decode('utf-8-sig')
    return list(csv.DictReader(io.StringIO(t),dialect=csv.Sniffer().sniff(t[:16384],delimiters=',;\t')))
s=get_bounded(ROOT+'overview_datasets.csv',2*1024*1024)
m=get_bounded(OBJ+'data_overview.csv',2*1024*1024)
assert hashlib.sha256(s).hexdigest()=='f9cef21bf183fbffe640b1645e3579425730d324c33ece41d7f280191e912bb6'
assert hashlib.sha256(m).hexdigest()=='e8e08f270c3f1320bb0d69f40db148d5a94b8dc0072d3fd2b963b19606b354f6'
src=rows(s);meta=rows(m)
dist=defaultdict(Counter)
for r in meta:dist[r['split']][r['original_dataset']]+=1
# Public source names and links, no personal contributor data.
source=[dict(dataset_name=r['dataset_name'],web_link=r['web_link'],note=r['note']) for r in src]
out=dict(source_overview=source,split_sources=dist)
Path('source_split_audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=True)+'\n')
print('SOURCE_SPLIT_AUDIT',json.dumps(out,ensure_ascii=True),flush=True)
