import json
from audit_rail_window_feasibility import choose,consecutive,label_stats,railbench_indices,DEV_OSDAR
def test_windows_no_gaps_or_label_selection():
    rr=[dict(id=str(k),source='a',index=k,compressed=3,uncompressed=4) for k in list(range(20))+list(range(30,46))]
    rr += [dict(id='b'+str(k),source='b',index=k,compressed=2,uncompressed=3) for k in range(4)]
    w=choose(rr);assert len(w)==3 and w==choose(list(reversed(rr)))
    assert len({r['source'] for x in w for r in x})==2
    assert len({r['id'] for x in w for r in x})==sum(map(len,w))
    for x in w:
        assert 4<=len(x)<=12 and all(b['index']==a['index']+1 for a,b in zip(x,x[1:]))
def test_size_and_ignore():
    o=dict(imageWidth=3584,imageHeight=1000,imageData='not decoded',shapes=[
        dict(label='person',points=[[1,1],[9,41]]),
        dict(label='pedestrian',points=[[10,10],[20,110]]),
        dict(label='people',points=[[0,0],[100,100]]),
        dict(label='person',points=[[20,20],[30,40]])])
    d,c=label_stats(json.dumps(o));assert d==[3584,1000]
    assert c['gt']==3 and c['ignored']==1 and c['embedded']==1
    assert c['native_lt32']==1 and c['h1792_lt32']==2 and c['h1792_32_96']==1
def test_public_train_and_nonsealed_only():
    rows=[]
    for s,scene,split,n in [('OSDaR23',DEV_OSDAR[0],'train',4),('OSDaR23','reserve','train',7),('OSDaR26_GAF','scene','val',10),('other','scene','train',5)]:
        rows.extend(dict(original_dataset=s,original_scene=scene,split=split,original_camera='c',original_frame_id=str(k)) for k in range(n))
    q=railbench_indices(rows)
    assert q['OSDaR23']['frames']==11 and q['OSDaR23']['unapproved_osdar23']==7
    assert q['OSDaR23']['frames_in_runs']==4 and q['other']['max_run']==5
    assert 'OSDaR26_GAF' not in q
