import zipfile
import pytest
import prepare_railgoerl25 as m
def test_layout_lock(monkeypatch):
    z=[zipfile.ZipInfo(m.CALIBRATION_PREFIX+'c_%05d.jpg'%i) for i in range(178)]
    counts={f'RGB/scene{j}/frame_':n for j,n in enumerate([500,500,500,500,500,500,501])}
    for group,n in counts.items():
        z += [zipfile.ZipInfo(group+'%05d.jpg'%i) for i in range(n)]
    monkeypatch.setattr(m,'EXPECTED_GROUPS',counts)
    s,g=m.inventory(z)
    assert s['images']==3679 and s['calibration_path_candidates']==178 and len(g)==7
    a=m.choose(s,g);assert len(a)==8 and all(len(r)==m.WINDOW for _,_,r in a)
    assert len({x[1] for _,_,r in a for x in r})==8*m.WINDOW and a==m.choose(s,g)
    s['calibration_path_candidates']=179;assert not m.choose(s,g)
def test_reject_unsafe_and_no_scene_inference():
    with pytest.raises(AssertionError):m.inventory([zipfile.ZipInfo('../bad.jpg')])
    s,g=m.inventory([zipfile.ZipInfo('frame_%05d.jpg'%i) for i in range(3501)]+[zipfile.ZipInfo(m.CALIBRATION_PREFIX+'c_%05d.jpg'%i) for i in range(178)])
    assert not m.choose(s,g)
def test_real_inventory_pinned():
    assert len(m.EXPECTED_GROUPS)==24 and sum(m.EXPECTED_GROUPS.values())==3501
    assert len(m.ARCHIVE_SHA)==64
