import json
import numpy as np
from run_cached_window_confirmation import plain,verify_local
from object_window_confirmation import score_rules,output,BASES,OLD,METHODS,MEAN_SCHEDULE
from object_window_recheck import output as old_output

def test_prediction_snapshot_preserves_scores_and_merge():
    a,b,l=.61,.43,.72
    q=dict(seed=np.array([20.,20.,10.,10.]),e=(a,b),region=(0,0,60,60),id=7)
    r=dict(seed=q['seed'],box=np.array([20.,20.,10.,10.,l]),scores=dict(
        crop_only=l,mean_shared=(a+b+l)/3,minimum=min(a,b,l),product=a*b*l,mean_full=(a+b+l)/3,**score_rules(a,b,l)))
    s={k:[q] for k in ('product','mean')};v={k:[r] for k in s}
    cache=json.loads(json.dumps(plain(dict(schedules=s,local=v))))
    verify_local(cache['schedules'],cache['local'])
    raw=np.array([[0,0,10,10,.5],[40,40,10,10,.2]],float)
    for m in METHODS:
        x=cache['local']['mean' if m in MEAN_SCHEDULE else 'product']
        x=[dict(i,box=np.asarray(i['box'])) for i in x]
        for base in BASES:
            for t in (0.,.1,.4,.75,1.01):
                np.testing.assert_array_equal(output(raw,x,base,m,t),output(raw,[r],base,m,t))
                if m in OLD:np.testing.assert_array_equal(output(raw,x,base,m,t),old_output(raw,[r],base,m,t))
