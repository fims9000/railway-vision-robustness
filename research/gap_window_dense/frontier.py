import csv,json,sys
from pathlib import Path
p=Path(sys.argv[1]);rows=list(csv.DictReader((p/'aggregate.csv').open()))
fields=['fraction','added','fp','tp','window_loss','long3','zone_window_loss','zone_long3']
for r in rows:
    for k in fields:r[k]=float(r[k])
out=[]
for d in sorted(set(r['domain'] for r in rows)):
    rr=[r for r in rows if r['domain']==d];base=next(r for r in rr if r['method']=='base')
    for f in [.25,.5,.75]:
        w=next(r for r in rr if r['method']=='window' and r['fraction']==f)
        comp=[r for r in rr if r['method']!='window' and r['fp']<=w['fp'] and r['added']<=w['added']]
        best=min(comp,key=lambda r:r['window_loss'])
        # At matched-or-lower actual false positives and accepted repair count.
        res=dict(domain=d,fraction=f,window_added=w['added'],window_added_fp=w['fp']-base['fp'],window_recovered_tp=w['tp']-base['tp'],window_loss_reduction=base['window_loss']-w['window_loss'],best_baseline=best['method'],best_baseline_fraction=best['fraction'],best_baseline_added=best['added'],best_baseline_added_fp=best['fp']-base['fp'],best_baseline_recovered_tp=best['tp']-base['tp'],best_baseline_loss_reduction=base['window_loss']-best['window_loss'],absolute_total_loss=base['window_loss'],window_long3=w['long3'],best_baseline_long3=best['long3'])
        if d=='rail_controlled':
            res.update(window_zone_loss_reduction=base['zone_window_loss']-w['zone_window_loss'],baseline_zone_loss_reduction=base['zone_window_loss']-best['zone_window_loss'],window_zone_long3=w['zone_long3'],baseline_zone_long3=best['zone_long3'])
        out.append(res)
(p/'frontier.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
