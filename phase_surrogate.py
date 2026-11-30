"""Per-plane phase surrogate: retain exact component/cross spectra and plane means."""
import argparse
import json
from pathlib import Path
import numpy as np
from coarse_null import features
from data import digest
from prepare_coarse import file_hash
from run import write


def scramble(a,seed):
    a=np.asarray(a,dtype='float64');n=a.shape[-1]
    if a.ndim!=3 or a.shape[-2]!=n or not np.isfinite(a).all():raise ValueError('Expected finite CHW square field')
    w=np.fft.fft2(np.random.default_rng(seed).normal(size=(n,n)))
    phase=w/np.maximum(abs(w),1e-30);phase[0,0]=1
    x=np.fft.ifft2(np.fft.fft2(a)*phase)
    if abs(x.imag).max()>1e-9:raise ValueError('Hermitian phase symmetry failed')
    return x.real


def per_plane(a):
    rows=[]
    for x in a:rows.append(features(x[None])['increments']['1'][1]['flatness'])
    rows=np.array(rows)
    return dict(mean=rows.mean(0).tolist(),median=np.median(rows,axis=0).tolist(),p10=np.quantile(rows,.1,axis=0).tolist(),p90=np.quantile(rows,.9,axis=0).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();data=Path(a.data)
    m=json.loads((data/'manifest.json').read_text());norm=json.loads((data/'normalization.json').read_text())
    if digest(m)!=norm['manifest_sha256'] or max(m['shape'])>128:raise ValueError('Expected bounded matching coarse data')
    raw=np.load(data/'val.npy')*np.array(norm['std'])[None,:,None,None]+np.array(norm['mean'])[None,:,None,None]
    surrogate=np.stack([scramble(x,9200+i) for i,x in enumerate(raw)])
    f=np.fft.fft2(raw);g=np.fft.fft2(surrogate)
    error=float(np.max(abs(abs(f)**2-abs(g)**2))/max(float(np.max(abs(f)**2)),1e-30))
    report=dict(manifest_sha256=digest(m),validation_array_sha256=file_hash(data/'val.npy'),planes=len(raw),source_hash=file_hash(__file__),max_relative_spectral_error=error,reference_features=features(raw),surrogate_features=features(surrogate),reference_per_plane_x_increment1_flatness=per_plane(raw),surrogate_per_plane_x_increment1_flatness=per_plane(surrogate),warning='Validation-only descriptive phase surrogate. Exact per-plane means, auto/cross spectra retained; common mode phases randomized. This controls for between-plane energy heterogeneity, not every higher-order property. Provisional split, no test data.')
    write(a.out,report);print(json.dumps({k:report[k] for k in ['planes','max_relative_spectral_error','reference_per_plane_x_increment1_flatness','surrogate_per_plane_x_increment1_flatness']},indent=2))


if __name__=='__main__':main()
