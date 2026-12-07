"""Summarize aggregate confirmation results without exporting observations."""
import argparse,csv,json
from pathlib import Path
from collections import Counter


def load(p):
 with p.open() as f:return list(csv.DictReader(f))

def summary(p):
 r=[x for x in load(p/'aggregate.csv') if x['condition']=='all'];b=next(x for x in r if x['method']=='fragments');g=next(x for x in r if x['method']=='path_group' and float(x['operating'])==.2);l=next(x for x in r if x['method']=='path_local' and float(x['operating'])==.2)
 def n(x,k):return int(x[k])
 def add(x):return n(x,'tp')-n(b,'tp')
 def brief(x):return dict(method=x['method'],operating=float(x['operating']),box_threshold=float(x['box_threshold']),added_tp=add(x),added_fp=n(x,'fp')-n(b,'fp'),wrong_pairs=n(x,'pair_fp'),correct_pairs=n(x,'pair_tp'),idf1=float(x['idf1']),recall=float(x['recall']),precision=float(x['precision']))
 valid=[x for x in r if (x['method'].startswith('global') or x['method']=='fragments') and n(x,'fp')<=n(g,'fp') and n(x,'pair_fp')<=n(g,'pair_fp')]
 best=max(valid,key=add);bestid=max(valid,key=lambda x:float(x['idf1']));gain=(add(g)-add(best))/add(best) if add(best)>0 else None
 m=json.loads((p/'manifest.json').read_text());s=load(p/'solver.csv');status=dict(Counter(x['status'] for x in s));gap=max((float(x['mipgap']) for x in s if x['mipgap'] not in ('','None')),default=0)
 checks=dict(recovery=gain is not None and gain>=.05 and add(g)>add(best),identity=float(g['idf1'])>=float(bestid['idf1'])-.02,ablation=n(g,'pair_fp')<n(l,'pair_fp') and add(l)>0 and add(g)>=.95*add(l),solver=all(k in ('0','empty') for k in status))
 return dict(confirm=m['confirm'],baseline=brief(b),path_group=brief(g),path_local=brief(l),strongest_feasible_global=brief(best),best_feasible_idf1=brief(bestid),relative_gain=gain,gate_checks=checks,gate_pass=all(checks.values()) if m['confirm'] else None,solver_status=status,max_mipgap=gap,trials=m['trials'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args();s=summary(a.results);t=json.dumps(s,indent=2);(a.results/'summary.json').write_text(t+'\n');print(t)
