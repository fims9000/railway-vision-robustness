"""Aggregate component ablations; diagnostic only, no policy selection."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from temporal_refinement_ablation import HEADS,VARIANTS
from support_shards import atomic,digest

def metrics(clips,method,grid,idx=None):
    q=Counter()
    for c in clips:q.update(c['curves'][method][idx])
    return dict(q)

def summarize_group(d):
    clips=d['clips'];raw=metrics(clips,'raw',d['raw_grid'],d['raw_grid'].index(.4))
    out={'baseline':raw,'variants':{}}
    for method in ['bank',*[f'{h}_{v}' for h in HEADS for v in VARIANTS]]:
        curve=[metrics(clips,method,d['grid'],i) for i in range(len(d['grid']))]
        tp_floor=[(i,x) for i,x in enumerate(curve) if x['tp']>=raw['tp']]
        fp_cap=[(i,x) for i,x in enumerate(curve) if x['fp']<=raw['fp']]
        best_fp=min(tp_floor,key=lambda z:(z[1]['fp'],-z[1]['tp'],z[0])) if tp_floor else None
        best_tp=max(fp_cap,key=lambda z:(z[1]['tp'],-z[1]['fp'],-z[0])) if fp_cap else None
        out['variants'][method]=dict(at04=curve[d['grid'].index(.4)],
            best_fp_at_tp_floor=None if best_fp is None else dict(threshold=d['grid'][best_fp[0]],**best_fp[1]),
            best_tp_at_fp_cap=None if best_tp is None else dict(threshold=d['grid'][best_tp[0]],**best_tp[1]))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows={}
    for f in a.runs.glob('**/result.json'):
        d=json.loads(f.read_text());assert d['status']=='COMPLETE' and d['frozen_verified'] and d['dataset']=='freight'
        assert d['group'] not in rows;rows[d['group']]=d
        for c in d['clips']:assert c['identity_sha']==digest(c['identity']) and c['frames']==len(c['identity'])
    assert set(rows)=={'7.12','7.19','7.24','8.3'}
    allclips=[c for d in rows.values() for c in d['clips']]
    pseudo=dict(clips=allclips,grid=next(iter(rows.values()))['grid'],raw_grid=next(iter(rows.values()))['raw_grid'])
    result=dict(status='COMPLETE_DIAGNOSTIC',groups={g:summarize_group(d) for g,d in rows.items()},
        pooled=summarize_group(pseudo),scope='Previously inspected Freight tune groups only; component ablation, not a new selected model.')
    stats={}
    for d in rows.values():
        for c in d['clips']:
            for h,labels in c['score_stats'].items():
                stats.setdefault(h,{})
                for label,metrics0 in labels.items():
                    stats[h].setdefault(label,{})
                    for k,v in metrics0.items():
                        if k=='counts':
                            q=stats[h][label].setdefault(k,Counter());q.update(v)
                        else:stats[h][label].setdefault(k,[]).append(v)
    for h,labels in stats.items():
        for label,metrics0 in labels.items():
            for k,v in metrics0.items():
                if k=='counts':metrics0[k]=dict(v)
                else:
                    x=np.asarray(v,float);metrics0[k]=np.quantile(x,[0,.1,.5,.9,.99,1]).round(6).tolist()
    result['score_stats']=stats
    atomic(a.output,result)
    base=result['pooled']['baseline']
    print('REFINEMENT_ABLATION',json.dumps({'baseline':[base['tp'],base['fp'],base['fn']],
        'variants':{k:{'at04':[v['at04']['tp'],v['at04']['fp'],v['at04']['fn']],
          'best_fp':None if v['best_fp_at_tp_floor'] is None else [v['best_fp_at_tp_floor']['tp'],v['best_fp_at_tp_floor']['fp']],
          'best_tp':None if v['best_tp_at_fp_cap'] is None else [v['best_tp_at_fp_cap']['tp'],v['best_tp_at_fp_cap']['fp']]}
          for k,v in result['pooled']['variants'].items()}},sort_keys=True),flush=True)
if __name__=='__main__':main()
