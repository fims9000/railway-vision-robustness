from collections import Counter
from summarize_selective_temporal import choose,gate,CANDIDATE
from selective_temporal import METHODS
from temporal_features_fuzzy import GRID

def fixture():
    # Every control has TP=10 FP=3 at .4; candidate TP=11 FP=2.
    groups={}
    for g in ('A','B'):
        groups[g]={}
        for m in METHODS:
            q=[]
            for t in GRID:
                tp,fp=(11,2) if m==CANDIDATE else (10,3)
                if t>.4:tp,fp=0,0
                if t<.4:fp=10
                q.append(Counter(tp=tp,fp=fp,fn=20-tp,gt=20,frames=1))
            groups[g][m]=q
    return groups

def test_gate_requires_real_increment_and_controls():
    g=fixture();p=choose(g)
    assert gate(p)[0]
    g['A']['selective_cosine']=g['A'][CANDIDATE].copy()
    g['B']['selective_cosine']=g['B'][CANDIDATE].copy()
    assert not gate(choose(g))[0]

def test_gate_disallows_pooled_improvement_masking_scene_loss():
    g=fixture()
    g['A'][CANDIDATE][GRID.index(.4)].update(tp=-2,fn=2)
    p=choose(g)
    assert not p[CANDIDATE]['eligible'] and not gate(p)[0]
