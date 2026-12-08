import numpy as np
from audit_temporal_complementarity import paired,object_gate

def test_paired_conservation_and_opportunity():
    gt=np.array([[1,1,0,0,10,20,1,1,1],[1,2,40,40,10,20,1,1,1],[1,3,80,80,10,20,0,1,1]],float)
    raw=np.array([[0,0,10,20,.8],[40,40,10,20,.1],[80,80,10,20,.9],[20,20,8,8,.9]])
    other=np.array([[0,0,10,20,.2],[40,40,10,20,.8]])
    q=paired(gt,raw,other,(0,0,1,1,100,100),.4,.4,{1:True,2:True})
    assert (q['raw_tp'],q['other_tp'],q['gain'],q['loss'],q['both'])==(1,1,1,1,0)
    assert (q['raw_fp'],q['other_fp'],q['fp_removed'],q['fp_added'])==(1,0,1,0)
    assert (q['union_oracle_tp'],q['raw_low_oracle_tp'],q['union_low_oracle_tp'])==(2,2,2)
    assert q['small_gain']==1 and q['small_loss']==1
    assert q['previous_raw_hit_current_miss']==q['previous_raw_hit_recovered']==1

def test_empty_and_duplicate():
    gt=np.empty((0,9));raw=np.array([[0,0,10,10,.5],[1,1,10,10,.7]]);other=np.array([[0,0,10,10,.5]])
    q=paired(gt,raw,other,(0,0,1,1,100,100),.4,.4)
    assert q['fp_common']==1 and q['fp_removed']==1 and q['union_oracle_tp']==0

def test_best_cell_and_small_nearest():
    a=np.full((4,4,4),.1,np.float32);a[:,1,2]=[.8,.7,.6,.9]
    r,l,q=object_gate([a],(62,37,1,1),(0,0,1,1,100,100),100)
    assert np.isclose(r,.6) and l==0 and np.argmin(q)==2
