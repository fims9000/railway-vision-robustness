import numpy as np
from collections import Counter
from object_window_confirmation import corroborate,score_rules,output,blank,add_prefix,at,best,BASES,OLD
from object_window_recheck import output as old_output

def test_conditional_score_boundary_and_monotonic():
    for l in np.linspace(0,1,11):
        assert corroborate(l,0)==l and l<=corroborate(l,1)<=1
        assert corroborate(l,.2)<=corroborate(l,.8)
    q=score_rules(.8,.6,.7)
    assert np.isclose(q['product_confirm'],.7+.3*.7*.48)
    assert q['mean_crop_only']==.7 and q['mean_confirm_shared']==q['mean_confirm_full']
    assert corroborate(0,1)==0 and corroborate(1,1)==1

def test_preserve_old_merge_and_prefix():
    raw=np.array([[0,0,10,10,.5],[40,40,10,10,.2]])
    local=[dict(box=np.array([20,20,10,10,.8]),scores={m:.7 for m in OLD}),
           dict(box=np.array([20,20,10,10,.9]),scores={m:.8 for m in OLD})]
    for b in BASES:
        for m in OLD:
            for t in (0,.4,.75,1.01):
                np.testing.assert_array_equal(output(raw,local,b,m,t),old_output(raw,local,b,m,t))

def test_exact_prefix_ties_and_reconstructed_grid():
    from run_temporal_fuzzy import metric
    gt=np.array([[1,1,0,0,10,10,1,1,1],[1,2,20,0,10,10,1,1,1],
        [1,3,40,0,10,10,1,8,1]],float)
    raw=np.array([[0,0,10,10,.6],[20,0,10,10,.4],[40,0,10,10,.4],[70,0,10,10,.1]])
    measure=lambda p:metric(gt,p,(1,1,1,1),False)[0]
    t=blank();add_prefix(t,np.empty((0,5)),raw,measure)
    for q in (.01,.1,.4,.4001,.6,1.01):
        assert at(t,q)==measure(raw[raw[:,4]>=q])
    r=best({'g':{'raw':t}},'raw',{'g':measure(raw[raw[:,4]>=.4])},True)
    assert r['counts']['tp']==2 and r['counts']['fp']==0

def test_no_local_detection_no_recovery():
    assert not len(output(np.empty((0,5)),[],.4,'product_confirm',.001))
