import numpy as np
import pytest
from benchmark import chain_risk,iou,simulate,edge_candidates,pred_rows,evaluate
from path_optimizer import solve,make_pool


def edge(i,j,p,frames=(),q=()):
 return dict(i=i,j=j,p=p,fills=[(t,np.asarray(b,dtype=float),np.zeros(13)) for t,b in frames],q=np.asarray(q,dtype=float))


def test_chain_union_and_saturation():
 assert chain_risk([])==0
 assert chain_risk([.1,.1,.1])==pytest.approx(1.0)
 assert chain_risk([.7,.7])==pytest.approx(2.4)


def test_budget_and_path_support():
 es=[edge(0,1,.9,[(1,[0,0,10,10])],[.8]),edge(1,2,.9,[(3,[0,0,10,10])],[.8])]
 links,fills,m=solve(es,3,.41,.41)
 assert len(links)==2 and len(fills)==2
 assert m['idrisk']==pytest.approx(.4)
 assert m['fprisk']==pytest.approx(.4)
 l,f,m=solve(es,3,0,1)
 assert not l and not f
 l,f,m=solve(es,3,1,0)
 assert len(l)==2 and not f


def test_disjoint_and_conflict():
 es=[edge(0,1,.9,[(1,[0,0,10,10])],[.9]),edge(2,3,.9,[(1,[0,0,10,10])],[.9]),edge(0,3,.8)]
 links,fills,m=solve(es,4,1,1)
 assert len({e['i'] for e in links})==len(links)
 assert len({e['j'] for e in links})==len(links)
 assert len(fills)==1
 assert len(links)==2


def test_time_order_and_perfect_metrics():
 fs=[np.array([[0,1,1,10,10],[1,1,1,10,10]],float),np.array([[3,1,1,10,10],[4,1,1,10,10]],float)]
 es=edge_candidates(fs);assert len(es)==1 and es[0]['i']==0 and es[0]['j']==1
 gt=np.array([[t,1,1,1,10,10] for t in range(5)],float)
 l=[edge(0,1,.9)];m=evaluate(gt,fs,np.array([1,1]),l,[(0,2,np.array([1,1,10,10]))])
 assert (m['tp'],m['fp'],m['fn'],m['idtp'],m['pair_tp'])==(5,0,0,5,1)


def test_simulation_deterministic():
 gt=np.array([[t,i,20*i+t,1,10,10] for i in [1,2] for t in range(20)],float)
 a,y,k=simulate(gt,'medium',11);b,z,h=simulate(gt,'medium',11)
 assert k==h and np.array_equal(y,z) and len(a)==len(b)
 assert all(np.array_equal(x,w) for x,w in zip(a,b))
