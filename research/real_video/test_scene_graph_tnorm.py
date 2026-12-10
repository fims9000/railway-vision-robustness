import numpy as np
import pytest
import scene_graph_tnorm as g

def test_tnorm_axioms():
    for a in (0.,.1,.5,.9,1.):
        for b in (0.,.2,.7,1.):
            for c in (0.,.3,.8,1.):
                x=g.tnorm_scores(a,b,c)
                assert 0<=x['graph_lukasiewicz']<=x['graph_product']+1e-12
                assert x['graph_product']<=x['graph_minimum']+1e-12<=1+1e-12
                y=g.tnorm_scores(c,a,b)
                for k in g.CANDIDATES:assert x[k]==pytest.approx(y[k])
        for k in g.CANDIDATES:assert g.tnorm_scores(a,1.,1.)[k]==pytest.approx(a)
    assert g.tnorm_scores(.8,.7,.6)['graph_lukasiewicz']==pytest.approx(.1)

def test_path_cover_is_global_and_one_to_one():
    nodes=[(0,0),(0,1),(1,0),(1,1),(2,0)]
    paths,edges=g.path_cover(nodes,[(0,2,.9,.9),(0,3,.8,.8),(1,2,.85,.85),(2,4,.9,.9)])
    assert (0,3) in edges and (1,2) in edges and (2,4) in edges
    assert sorted(x for p in paths for x in p)==list(range(5))

def fake_scene(monkeypatch):
    def flow(a,b):return np.zeros((*a.shape,2),np.float32),np.zeros((*a.shape,2),np.float32)
    monkeypatch.setattr(g,'optical_pair',flow)
    images=[np.full((100,100,3),t,np.uint8) for t in range(14)]
    raw=[np.array([[10.,10.,20.,40.,.95]]) if t in (0,1,7,13) else np.empty((0,5)) for t in range(14)]
    return images,raw

def test_long_path_gaps_no_recursive_or_synthetic_output(monkeypatch):
    ims,raw=fake_scene(monkeypatch);graph,plans=g.plan_scene(ims,raw)
    assert graph['stats']['graph_max_span']==14
    assert graph['stats']['graph_long_gap_links']==2
    assert graph['stats']['graph_nodes']==4
    assert all(len(plans[t]['schedules']['graph'])==1 for t in (2,3,4,5,6,8,9,10,11,12))
    assert plans[4]['schedules']['graph'][0]['frames'][0]<4<plans[4]['schedules']['graph'][0]['frames'][1]
    local,_=g.recheck_frame(ims[4],plans[4],lambda im,size:np.empty((0,5)))
    assert not len(g.output(raw[4],local,.4,'graph_minimum',.01))
    local,diag=g.recheck_frame(ims[4],plans[4],lambda im,size:np.array([[10.,10.,20.,40.,.9]]))
    assert len(local['graph'])==1
    p=g.output(raw[4],local,.4,'graph_product',.01)
    assert len(p)==1 and np.array_equal(p[0,:4],local['graph'][0]['box'][:4])
    assert diag['graph_queries']<=4
    assert graph['stats']['graph_nodes']==4

def test_no_graph_when_only_one_observation(monkeypatch):
    ims,raw=fake_scene(monkeypatch);raw=[raw[0],*([np.empty((0,5))]*13)]
    graph,plans=g.plan_scene(ims,raw)
    assert graph['stats']['graph_links']==0 and not any(p['schedules']['graph'] for p in plans)

def test_runner_integrates_actual_output_contract(monkeypatch):
    from run_scene_graph_tnorm import score_clip
    ims,raw=fake_scene(monkeypatch)
    class Detector:
        def infer(self,im,size):
            t=int(im[0,0,0]);p=raw[t] if size==1792 else np.array([[10.,10.,20.,40.,.9]])
            return p.copy(),[0,0,1.,1.,100,100]
    records=[(t,im,np.array([[t,1,10,10,20,40,1,1,1]],float),dict(id=str(t),index=t)) for t,im in enumerate(ims)]
    out=score_clip(Detector(),records,'synthetic',True)
    assert out['frames']==14 and out['segments']==[14]
    assert out['diagnostics']['raw_missing']==10
    assert out['diagnostics']['graph_local_covered']==10
    assert out['curves']['graph_crop']['0.4'][g.GRID.index(.65)]['tp']==14
    assert out['curves']['graph_minimum']['0.4'][g.GRID.index(1.01)]['tp']==4
    assert out['curves']['graph_product']['0.4'][g.GRID.index(.01)]['tp']==14
