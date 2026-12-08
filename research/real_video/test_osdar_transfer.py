import numpy as np,pytest
from run_osdar_transfer import parse_gt,member,CAM
def test_gt_camera_bbox_and_crowd():
    doc={'objects':{'a':{'type':'person'},'b':{'type':'person'},'c':{'type':'crowd'}}}
    def obj(name,vals):return {'object_data':{'bbox':[{'name':name,'val':vals}]}}
    fr={'objects':{'a':obj(CAM+'__bbox__person',[10,20,30,40]),'b':obj('rgb_left__bbox__person',[10,20,30,40]),'c':obj(CAM+'__bbox__crowd',[30,30,20,20])}}
    g,c=parse_gt(doc,fr,100,100)
    assert c and g.shape==(1,9)
    assert np.allclose(g[0,2:6],[0,0,25,40])
def test_uri():
    f='rgb_highres_center/a.png';assert member({'seq/'+f:None},'seq',f)=='seq/'+f
    with pytest.raises(AssertionError):member({},'seq','../'+f)
    with pytest.raises(ValueError):member({'x/'+f:None,'y/'+f:None},'seq',f)
