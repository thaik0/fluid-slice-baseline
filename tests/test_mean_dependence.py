import numpy as np
from audit_mean_dependence import audit


def test_energy_decomposition_detects_dependence_and_product_marginals():
    m=np.linspace(.1,.8,16);f=1-m;n=8
    wave=np.broadcast_to(np.cos(np.arange(n)*2*np.pi/n),(n,n))
    raw=np.sqrt(2*m)[:,None,None,None]+np.sqrt(4*f)[:,None,None,None]*wave[None,None]
    d=audit(raw,4)
    assert abs(d['plane_mean_energy_vs_fluctuation_energy_correlation']+1)<1e-12
    assert d['total_energy_std']<1e-12 and d['independent_same_marginals_total_energy_std']>.1
    # Enumerating the empirical product destroys pairing while retaining both marginals.
    independent=np.sqrt(2*m)[:,None,None,None,None]+np.sqrt(4*f)[None,:,None,None,None]*wave[None,None,None]
    d=audit(independent.reshape(-1,1,n,n),4)
    assert abs(d['plane_mean_energy_vs_fluctuation_energy_correlation'])<1e-12
    assert abs(d['total_energy_std']-d['independent_same_marginals_total_energy_std'])<1e-12
