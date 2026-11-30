import numpy as np
from phase_surrogate import scramble
from coarse_null import features


def test_phase_surrogate_preserves_means_and_cross_spectra_but_changes_structure():
    n=64;x=np.arange(n)*2*np.pi/n;pulse=np.broadcast_to(np.exp(-((x-np.pi)/.16)**2),(n,n));a=np.stack([2+pulse,3+2*pulse,4-pulse])
    b=scramble(a,22);f=np.fft.fft2(a);g=np.fft.fft2(b)
    np.testing.assert_allclose(a.mean((-2,-1)),b.mean((-2,-1)),atol=1e-13)
    for i in range(3):
        for j in range(3):np.testing.assert_allclose(f[i]*f[j].conj(),g[i]*g[j].conj(),atol=1e-8,rtol=1e-10)
    assert features(a[None])['increments']['1'][1]['flatness'][0]>2*features(b[None])['increments']['1'][1]['flatness'][0]
