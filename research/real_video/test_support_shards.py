import numpy as np,pytest
from support_shards import TUNE,TEST,MODES,GRID,CONTROLS,init,add_frame,exclude,complete,calibrate,load_best,atomic,digest,choose_shards,summarize
def identity(g,role='tune',cal=None):
    return dict(group=g,role=role,model_sha='model',source_policy_sha='policy',calibration_sha=cal)
def shard(g):
    x=init(identity(g),['a'])
    grids={m:np.zeros((len(GRID),len(GRID),2),int) for m in MODES}
    for v in grids.values():v[:]=[1,0]
    grids['bonus'][4,4]=[2,0]
    # A higher TP cell violates the cap in one group only.
    grids['agreement'][3,3]=[3,1 if g==TUNE[0] else 0]
    add_frame(x,'a',3,{'raw':(1,0)},grids);assert complete(x)
    return x
def test_groupwise_calibration_and_blocked_missing(tmp_path):
    xs=[shard(g) for g in TUNE]
    for i,x in enumerate(xs):atomic(tmp_path/str(i)/'checkpoint.json',x)
    ps=list(tmp_path.glob('**/checkpoint.json'))
    assert calibrate(choose_shards(ps,TUNE,'tune'))['selected']=='bonus'
    assert calibrate(xs)['modes']['bonus']['thresholds']==[GRID[4],GRID[4]]
    with pytest.raises(RuntimeError):choose_shards(ps[1:],TUNE,'tune')
def test_resume_and_exclusion(tmp_path):
    ident=identity(TUNE[0]);x=init(ident,['a','b'])
    exclude(x,'a','ambiguous_person');assert not complete(x)
    p=tmp_path/'checkpoint.json';atomic(p,x)
    y=load_best([p],ident,['a','b']);assert y['done']==x['done']
    grids={m:np.zeros((len(GRID),len(GRID),2),int) for m in MODES}
    add_frame(y,'b',0,{'raw':(0,0)},grids);assert complete(y)
    with pytest.raises(AssertionError):add_frame(y,'b',0,{'raw':(0,0)},grids)
    assert load_best([p],dict(ident,model_sha='changed'),['a','b'])['done']=={}
def test_fixed_summary_and_no_duplicate(tmp_path):
    cal=calibrate([shard(g) for g in TUNE]);xs=[]
    for g in TEST:
        x=init(identity(g,'test',digest(cal)),['a'])
        methods={m:(1,0) for m in CONTROLS};methods.update({'support_'+m:(2,0) for m in MODES});methods['selected']=(2,0)
        add_frame(x,'a',2,methods);assert complete(x);xs.append(x)
    s=summarize(xs,cal);assert s['pooled_gain']==len(TEST) and len(s['gain_groups'])==len(TEST)
    xs[0]['identity']['calibration_sha']='invalid'
    with pytest.raises(AssertionError):summarize(xs,cal)
