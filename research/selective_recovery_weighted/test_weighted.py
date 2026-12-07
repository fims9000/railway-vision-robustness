import numpy as np
from weighted import risk,local_risk,solve_weighted

def test_two_nodes():
    assert np.isclose(risk([3,5],[.2]),3)
    assert np.isclose(risk([3,5],[.2]),local_risk([3,5],[.2]))

def test_split_invariance():
    assert np.isclose(risk([3,5,7],[.3,.4]),risk([3,2,3,7],[.3,0.,.4]))
    assert np.isclose(risk([3,5,7],[.8,.7]),risk([3,2,3,7],[.8,0.,.7]))

def test_unsaturated_closed_form():
    w=np.array([2.,3.,5.,7.]);e=np.array([.1,.2,.3])
    expected=sum(e[k]*w[:k+1].sum()*w[k+1:].sum() for k in range(len(e)))
    assert np.isclose(risk(w,e),expected)

def test_risk_controls_pair_of_long_tracks():
    fs=[np.zeros((50,5)),np.zeros((50,5))]
    es=[{'i':0,'j':1,'p':.9,'q':np.array([]),'fills':[]}]
    links,boxes,meta=solve_weighted(es,fs,.2)
    assert links==[] and boxes==[] and meta['idrisk']==0
    fs=[np.zeros((5,5)),np.zeros((5,5))]
    links,boxes,meta=solve_weighted(es,fs,.2)
    assert len(links)==1 and meta['idrisk']<=meta['budget_id']
