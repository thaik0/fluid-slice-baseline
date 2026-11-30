import numpy as np
from coarse_null import fit,draw,features


def test_cross_spectral_null_preserves_phase_relations_and_real_fields():
    n=16;x=np.arange(n)*2*np.pi/n;rng=np.random.default_rng(3)
    planes=[]
    for phase in rng.uniform(0,2*np.pi,30):
        v=np.broadcast_to(np.cos(x+phase),(n,n));planes.append(np.stack([2*v,v,-v]))
    means,root=fit(planes);a=draw(means,root,22)
    np.testing.assert_allclose(a[0],2*a[1],atol=1e-7);np.testing.assert_allclose(a[2],-a[1],atol=1e-7)
    np.testing.assert_allclose(a,draw(means,root,22),atol=0)
    generated=np.stack([draw(means,root,i) for i in range(400)])
    assert abs(np.mean(generated[:,1]**2)/.5-1)<.15
    assert generated.dtype==np.float64 and np.isfinite(generated).all()


def test_increment_flatness_distinguishes_non_gaussian_fields():
    rng=np.random.default_rng(22);a=rng.normal(size=(40,3,32,32));b=features(a)
    np.testing.assert_allclose(b['increments']['1'][0]['flatness'],3,atol=.1)
    a[:,:,:,0]*=20
    assert min(features(a)['increments']['1'][1]['flatness'])>10
