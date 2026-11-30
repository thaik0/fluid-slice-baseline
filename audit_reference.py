"""CPU-only canonical full-validation spectral reference; no new generation."""
import argparse
import json
from pathlib import Path
import numpy as np
from data import digest
from prepare_coarse import file_hash
from refinement import spectrum
from run import write


def canonical(fields,coarse_size):
    n=fields.shape[-1];k=np.fft.fftfreq(n)*n;mask=np.hypot(k[:,None],k[None,:])<coarse_size/2
    full=[];res=[];means=[]
    for x in fields:
        x=np.asarray(x,dtype='float64')[None]
        if not np.isfinite(x).all():raise ValueError('Nonfinite reference field')
        low=np.fft.ifft2(np.fft.fft2(x)*mask).real
        full.append(spectrum(x));res.append(spectrum(x-low));means.append(x.mean((-2,-1))[0].tolist())
    return dict(planes=len(full),full_spectrum=np.mean(full,0).tolist(),residual_spectrum=np.mean(res,0).tolist(),plane_means=means)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--coarse',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    data=Path(a.data);coarse=Path(a.coarse);m=json.loads((data/'manifest.json').read_text());cm=json.loads((coarse/'manifest.json').read_text());norm=json.loads((data/'normalization.json').read_text());cn=json.loads((coarse/'normalization.json').read_text())
    if digest(m)!=norm['manifest_sha256'] or digest(cm)!=cn['manifest_sha256'] or cm['coarsening']['source_manifest_sha256']!=digest(m):raise ValueError('Reference provenance mismatch')
    if max(m['shape'])>384:raise ValueError('Bounded audit supports grids <=384')
    valhash=file_hash(data/'val.npy')
    if valhash!=cm['coarsening']['source_array_sha256']['val']:raise ValueError('Validation source changed')
    val=np.load(data/'val.npy',mmap_mode='r');mu=np.array(norm['mean'])[:,None,None];sd=np.array(norm['std'])[:,None,None]
    class Physical:
        shape=val.shape
        def __iter__(self):return (np.asarray(x,dtype='float64')*sd+mu for x in val)
    r=canonical(Physical(),cm['shape'][0]);r.update(manifest_sha256=digest(m),validation_array_sha256=valhash,coarse_manifest_sha256=digest(cm),source_hash=file_hash(__file__),warning='All prepared validation planes, not an independent test set. Canonical descriptive reference only; no generation/training/test data.')
    cv=np.load(coarse/'val.npy',mmap_mode='r')*np.array(cn['std'])[None,:,None,None]+np.array(cn['mean'])[None,:,None,None]
    cs=spectrum(cv);limit=min(16,cm['shape'][0]//2-1)
    err=float(np.max(abs(np.array(r['full_spectrum'])[1:limit+1]-cs[1:limit+1])/np.maximum(cs[1:limit+1],1e-30)))
    if err>1e-5:raise ValueError('Fine/coarse common reference shells disagree')
    r['common_shell_max_relative_error']=err;write(a.out,r);print(json.dumps(dict(planes=r['planes'],common_shell_max_relative_error=err,first_shell=r['full_spectrum'][1]),indent=2))


if __name__=='__main__':main()
