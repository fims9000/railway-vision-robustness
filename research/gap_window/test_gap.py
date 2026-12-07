import numpy as np
from gap_experiment import triangular,selection,gap_stats

def test_window_identity():
    for L in range(1,10):
        for r in range(1,L+1):
            assert triangular(L)-triangular(r-1)-triangular(L-r)==r*(L-r+1)

def test_center_priority():
    box=np.array([0.,0.,10.,10.])
    c=[(0,r,r,box,.8,0) for r in range(1,6)]
    assert selection(c,[5],np.empty((0,6)),1,'window')[0][1]==3
    assert selection(c,[5],np.empty((0,6)),1,'confidence')[0][1]==1

def test_match_and_zone():
    gt=np.array([[t,1,0,0,10,10] for t in range(1,6)],float)
    pred=gt[[2]]
    z={(t,1) for t in range(1,6)}
    m=gap_stats(gt,pred,z)
    assert m['tp']==1 and m['fn']==4 and m['window_loss']==6 and m['zone_longest_sum']==2
