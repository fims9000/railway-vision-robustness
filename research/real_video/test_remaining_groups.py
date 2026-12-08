from run_remaining_groups import select_windows,FIT_TUNE,EXPECTED,PREVIOUS_FULL_OR_TINY,fixed_methods
import numpy as np
def test_group_disjoint():
    for d in EXPECTED:
        assert not EXPECTED[d]&FIT_TUNE[d]
        assert not EXPECTED[d]&PREVIOUS_FULL_OR_TINY[d]
def test_selection_deterministic_diversity():
    p=[(f'label/A_{i}.json',f'image/A_{i}.png') for i in range(10)]+[(f'label/B_{i}.json',f'image/B_{i}.png') for i in range(10)]
    a=select_windows(p,4)
    assert a==select_windows(p[::-1],4)
    assert len(set(a))==4
    assert sum('/A_' in im for _,im in a)==2
def test_fixed_gate_keeps_original():
    a=np.array([[0,0,10,10,.3]]);b=np.array([[20,0,10,10,.85]])
    p=dict(raw=a,head=b,larger=b,raw1280=a,flip=a)
    t=dict(raw=[.7],head=[.6],shared_head=[.25,.8],equal_head=[.8,.8],larger=[.4],raw1280=[.7],flip_ensemble=[.25,1.01],pretrained_ensemble=[.3,.4])
    v=fixed_methods(p,dict(thresholds=t))
    assert np.array_equal(v['shared_head'],np.vstack([a,b]))
