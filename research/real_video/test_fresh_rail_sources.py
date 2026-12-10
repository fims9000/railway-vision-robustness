import pytest
from audit_fresh_rail_sources import mot_rows,unified_rows,archive_magic,Page

def test_annotation_format():
    a=mot_rows(b'15,107,459,299,59,167,1,-1,-1,-1\n')
    b=unified_rows(b'459,299,518,466,adult,107\n',15)
    assert tuple(a[0][:6])==b[0][:6] and b[0][-1]=='adult'
    with pytest.raises(AssertionError):mot_rows(b'15,107,459,299,0,167,1,-1,-1,-1\n')
    with pytest.raises(AssertionError):mot_rows(b'15,107,459,299,59,167,1,-1,-1,-1\n15,107,459,299,59,167,1,-1,-1,-1\n')

def test_public_page_parser_and_magic():
    p=Page();p.feed('<title>Public data</title><a href="/abc.7z">Download</a>')
    assert p.links==['/abc.7z'] and not p.has_password
    p.feed('<form><input type="password"></form>')
    assert p.has_password and p.has_form
    assert archive_magic(bytes.fromhex('377abcaf271c'))=='7z'
    assert archive_magic(b'PK\x03\x04')=='zip'
    assert archive_magic(b'<html>') is None
