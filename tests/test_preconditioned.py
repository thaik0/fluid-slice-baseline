from argparse import Namespace
import json
import numpy as np
import pytest
import torch
from data import digest
from preconditioned_coarse import encode,decode,project,prepare,load,train,evaluate


def test_codec_scaling_and_phase_roundtrip():
    n=32;x=np.arange(n)*2*np.pi/n
    raw=np.broadcast_to(2+np.cos(x+.3)+.3*np.sin(7*x),(2,3,n,n)).copy()
    k=np.fft.fftfreq(n)*n;mask=(np.hypot(k[:,None],k[None,:])<n/2);mask[0,0]=False
    root=np.zeros((n,n,3,3),dtype='complex128')
    for i,v in enumerate([.1,.2,.3]):root[:,:,i,i]=mask*v
    inverse=np.linalg.pinv(root)
    y=encode(raw,inverse);out=decode(y,root,raw.mean((-2,-1)))
    np.testing.assert_allclose(out,raw,atol=1e-13)
    np.testing.assert_allclose(y.mean((-2,-1)),0,atol=1e-16)


def test_train_only_codec_and_end_to_end_without_test_data(tmp_path):
    torch.set_num_threads(1);rng=np.random.default_rng(9);data=tmp_path/'source';data.mkdir()
    m=dict(data_kind='fourier_coarsened_prepared_planes',shape=[16,16],spacing=.2,channels=['u','v','w'])
    norm=dict(mean=[1.,2.,3.],std=[2.,3.,4.],manifest_sha256=digest(m));(data/'manifest.json').write_text(json.dumps(m));(data/'normalization.json').write_text(json.dumps(norm))
    for split,count in [('train',8),('val',3)]:np.save(data/f'{split}.npy',rng.normal(size=(count,3,16,16)).astype('float32'))
    prepared=tmp_path/'prepared';prepare(data,prepared);meta,codec=load(data,prepared)
    assert max(meta['roundtrip_max_error'].values())<1e-8 and not (data/'test.npy').exists()
    a=Namespace(data=str(data),prepared=str(prepared),out=str(tmp_path/'train'),device='cpu',seed=42,updates=2,samples=2,steps=2,checkpoint=None,command='train')
    train(a,meta);a.checkpoint=str(tmp_path/'train/checkpoint-2.pt');a.out=str(tmp_path/'eval');a.command='evaluate';evaluate(a,meta,codec)
    report=json.loads((tmp_path/'eval/evaluation.json').read_text());assert np.isfinite(report['spectrum_relative_l1'])
    assert np.load(tmp_path/'eval/generated.npy').shape==(2,3,16,16)
    root=codec['root'].copy();means=codec['training_plane_means'].copy()
    np.save(data/'val.npy',np.load(data/'val.npy')+20)
    with pytest.raises(ValueError,match='Source arrays'):load(data,prepared)
    other=tmp_path/'other';prepare(data,other);_,new=load(data,other)
    np.testing.assert_allclose(root,new['root'],atol=0);np.testing.assert_allclose(means,new['training_plane_means'],atol=0)


def test_three_seed_job_has_one_ten_minute_budget():
    import os,subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    r=subprocess.run(['bash','scripts/preconditioned_coarse.slurm'],cwd=root,env=dict(os.environ,PRECONDITIONED_DRY_RUN='1'),capture_output=True,text=True,check=True)
    assert 'training_seeds=42,43,44 updates_each=5000 evaluations=1000,3000,5000 samples_each=32' in r.stdout
    assert 'max_job_minutes=10 max_job_gpu_hours=0.1666666667' in r.stdout


def test_decoded_white_noise_matches_the_independent_gaussian_null():
    from coarse_null import fit,draw
    rng=np.random.default_rng(2);n=16;raw=rng.normal(size=(12,3,n,n));means,root=fit(raw)
    k=np.fft.fftfreq(n)*n;mask=np.hypot(k[:,None],k[None,:])<n/2;mask[0,0]=False;root*=mask[...,None,None]
    s=25;rng=np.random.default_rng(s);white=rng.normal(size=(3,n,n));latent=np.fft.ifft2(np.fft.fft2(white)*mask).real;mean=means[int(rng.integers(len(means)))]
    np.testing.assert_allclose(decode(latent,root,mean),draw(means,root,s),atol=1e-12)
