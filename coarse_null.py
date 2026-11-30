"""Train-only multichannel Gaussian Fourier null for prepared coarse velocity planes."""
import argparse
import json
from pathlib import Path
import numpy as np
from data import digest
from prepare_coarse import file_hash
from refinement import spectrum
from run import write


def fit(a):
    a=np.asarray(a,dtype='float64');n=a.shape[-1]
    if a.ndim!=4 or not len(a) or a.shape[-2]!=n or not np.isfinite(a).all():raise ValueError('Expected finite NCHW square fields')
    means=a.mean((-2,-1));cov=np.zeros((n,n,a.shape[1],a.shape[1]),dtype='complex128')
    for x,mean in zip(a,means):
        f=(np.fft.fft2(x-mean[:,None,None])/n**2).transpose(1,2,0)
        cov+=f[..., :,None]*f[...,None,:].conj()
    cov/=len(a);cov[0,0]=0
    vals,vec=np.linalg.eigh(cov)
    if vals.min() < -1e-10*max(1,float(vals.max())):raise ValueError('Non-positive covariance')
    root=(vec*np.sqrt(np.maximum(vals,0))[...,None,:])@vec.conj().swapaxes(-1,-2)
    return means,root


def draw(means,root,seed):
    rng=np.random.default_rng(seed);n=root.shape[0];c=root.shape[-1]
    z=np.fft.fft2(rng.normal(size=(c,n,n)))/n
    f=np.einsum('yxij,jyx->iyx',root,z)
    raw=np.fft.ifft2(f*n**2)
    if abs(raw.imag).max()>1e-8:raise ValueError('Hermitian interpolation failed')
    return raw.real+means[int(rng.integers(len(means)))][:,None,None]


def features(a):
    a=np.asarray(a,dtype='float64')
    if a.ndim!=4 or not len(a) or not np.isfinite(a).all():raise ValueError('Expected finite nonempty fields')
    means=a.mean((-2,-1));fluc=a-means[:,:,None,None]
    v=(fluc**2).mean((0,2,3))
    result=dict(plane_mean_mean=means.mean(0).tolist(),plane_mean_std=means.std(0).tolist(),fluctuation_variance=v.tolist(),fluctuation_flatness=((fluc**4).mean((0,2,3))/np.maximum(v*v,1e-30)).tolist(),increments={})
    for r in [1,2,4,8,16]:
        if r>=a.shape[-1]//2:continue
        row=[]
        for ax in [-2,-1]:
            d=np.roll(a,r,axis=ax)-a;v=(d*d).mean((0,2,3));row.append(dict(variance=v.tolist(),flatness=((d**4).mean((0,2,3))/np.maximum(v*v,1e-30)).tolist()))
        result['increments'][str(r)]=row
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--samples',type=int,default=64);a=p.parse_args()
    if not 1<=a.samples<=128:p.error('Use 1–128 samples for this bounded CPU diagnostic')
    data=Path(a.data);out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh output directory')
    m=json.loads((data/'manifest.json').read_text());norm=json.loads((data/'normalization.json').read_text())
    if digest(m)!=norm['manifest_sha256'] or m.get('data_kind')!='fourier_coarsened_prepared_planes':raise ValueError('Expected matching prepared coarse data')
    if max(m['shape'])>128:raise ValueError('CPU null diagnostic is limited to coarse grids <=128')
    mu=np.array(norm['mean'])[None,:,None,None];sd=np.array(norm['std'])[None,:,None,None]
    train=np.load(data/'train.npy')*sd+mu;val=np.load(data/'val.npy')*sd+mu
    means,root=fit(train);generated=np.stack([draw(means,root,7200+i) for i in range(a.samples)])
    report=dict(kind='train_fitted_gaussian_cross_spectral_null',manifest_sha256=digest(m),training_planes=len(train),validation_planes=len(val),samples=a.samples,seeds=list(range(7200,7200+a.samples)),reference_features=features(val),null_features=features(generated),reference_spectrum=spectrum(val).tolist(),null_spectrum=spectrum(generated).tolist(),train_spectrum=spectrum(train).tolist(),source_hash=file_hash(__file__),warning='Training-only Fourier cross-covariance plus jointly bootstrapped training plane means. Second-order agreement is built into the prior; no learned flow, phase coherence or turbulence fidelity is established. Validation split is provisional. Test array not opened.')
    out.mkdir(parents=True);np.save(out/'null-example.npy',generated[:2]);write(out/'gaussian-null.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['reference_spectrum','null_spectrum','train_spectrum','seeds']},indent=2))


if __name__=='__main__':main()
