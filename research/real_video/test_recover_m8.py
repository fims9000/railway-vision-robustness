import pytest
from recover_m8 import retry_delay
def test_retry_only_rate_limit():
    j=[dict(name='verify',id=1,conclusion='success'),dict(name='folds (2, 42)',id=2,conclusion='failure'),dict(name='summary',id=3,conclusion='failure')]
    l={2:'M8_ACQUIRE\nrun_support_shard.py\nRuntimeError: HTTP 429; retry deferred; Retry-After=10',3:'AssertionError: not all prospectively specified folds/seeds complete'}
    assert retry_delay(j,l)==70
    l[2]='M8_ACQUIRE\nrun_support_shard.py\nAssertionError: model mismatch'
    with pytest.raises(AssertionError):retry_delay(j,l)
