import zipfile
import pytest
from prepare_railgoerl25 import inventory,choose,WINDOW
def test_layout_lock():
    z=[zipfile.ZipInfo('RGB/calibration/c_%05d.jpg'%i) for i in range(179)]
    z += [zipfile.ZipInfo('RGB/scene%d/frame_%05d.jpg'%(j,i)) for j in range(7) for i in range(500)]
    s,g=inventory(z)
    assert s['images']==3679 and s['calibration_path_candidates']==179 and len(g)==7
    a=choose(s,g);assert len(a)==8 and all(len(r)==WINDOW for _,_,r in a)
    assert len({x[1] for _,_,r in a for x in r})==8*WINDOW
    assert a==choose(s,g)
    s['calibration_path_candidates']=178;assert not choose(s,g)
def test_reject_unsafe_and_no_scene_inference():
    with pytest.raises(AssertionError):inventory([zipfile.ZipInfo('../bad.jpg')])
    s,g=inventory([zipfile.ZipInfo('frame_%05d.jpg'%i) for i in range(3500)]+[zipfile.ZipInfo('calib/c_%05d.jpg'%i) for i in range(179)])
    assert not choose(s,g)
