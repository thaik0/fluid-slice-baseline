import pytest
from collect_preconditioned import flatness_error


def test_flatness_score_is_scale_free_and_requires_matching_grid():
    real=dict(increments={'1':[dict(flatness=[6.,6.,6.]),dict(flatness=[6.,6.,6.])]})
    gaussian=dict(increments={'1':[dict(flatness=[3.,3.,3.]),dict(flatness=[3.,3.,3.])]})
    assert flatness_error(real,real)==0 and flatness_error(gaussian,real)==.5
    with pytest.raises(ValueError):flatness_error(dict(increments={}),real)
