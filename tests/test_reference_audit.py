import numpy as np
from audit_reference import canonical


def test_canonical_reference_uses_all_planes_and_splits_physical_modes():
    n=32;x=np.arange(n)*2*np.pi/n
    a=np.stack([np.broadcast_to(5+amp*np.cos(x)+.5*np.cos(7*x),(3,n,n)) for amp in [1,2]])
    r=canonical(a,8)
    assert r['planes']==2
    np.testing.assert_allclose(r['full_spectrum'][1],1.875,atol=1e-13)
    np.testing.assert_allclose(r['residual_spectrum'][7],.1875,atol=1e-13)
    assert sum(r['residual_spectrum'][:4])<1e-25
    np.testing.assert_allclose(r['plane_means'],5,atol=1e-14)
