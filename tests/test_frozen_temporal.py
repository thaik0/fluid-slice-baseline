import json
import numpy as np
import pytest
import torch
from assess_frozen_temporal import sample_latent,prior_gain,load_windows
from preconditioned_coarse import project
from prepare_coarse import file_hash
from data import digest


def test_matched_solvers_against_exact_gaussian_transport():
    class Gaussian(torch.nn.Module):
        def forward(self,x,t):return ((2*t-1)/((1-t)**2+t*t))*x
    torch.set_num_threads(1);z=torch.randn((3,3,16,16),generator=torch.Generator().manual_seed(1));target=project(z)
    e=sample_latent(Gaussian(),z,64,'euler');h=sample_latent(Gaussian(),z,32,'heun')
    ee=float((e-target).square().mean().sqrt());he=float((h-target).square().mean().sqrt())
    assert he<ee/10 and he<1e-3
    assert abs(h.mean((-2,-1))).max()<1e-7
    with pytest.raises(ValueError):sample_latent(Gaussian(),z,64,'bad')
    raw=target.numpy();g=prior_gain(.8*raw,raw)
    assert abs(g['first_shell_real_linear_gain_from_prior']-.8)<1e-6
    assert abs(g['first_shell_energy_explained_by_gain']-1)<1e-6


def test_assessment_loader_rejects_changed_arrays_or_source(tmp_path):
    plan=dict(kind='unused_temporal_assessment',source_manifest_sha256='frozen',source_shape=[32,32],channels=['u','v','w'],windows=[dict(label='a',planes=2)])
    (tmp_path/'assessment-plan.json').write_text(json.dumps(plan));d=tmp_path/'a';d.mkdir();np.save(d/'fine-physical.npy',np.ones((2,3,32,32),dtype='float32'));np.save(d/'coarse-physical.npy',np.ones((2,3,8,8),dtype='float32'))
    prep=dict(plan_sha256=digest(plan),fine_shape=[32,32],coarse_shape=[8,8],windows=[dict(label='a',fine_array_sha256=file_hash(d/'fine-physical.npy'),coarse_array_sha256=file_hash(d/'coarse-physical.npy'))]);(tmp_path/'preparation.json').write_text(json.dumps(prep))
    _,rows=load_windows(tmp_path,'frozen');assert rows[0][1].shape==(2,3,32,32)
    with pytest.raises(ValueError,match='provenance'):load_windows(tmp_path,'wrong')
    np.save(d/'coarse-physical.npy',np.zeros((2,3,8,8),dtype='float32'))
    with pytest.raises(ValueError,match='changed'):load_windows(tmp_path,'frozen')


def test_combined_job_is_bounded_without_training_or_refitting():
    import os,subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    r=subprocess.run(['bash','scripts/frozen_temporal.slurm'],cwd=root,env=dict(os.environ,FROZEN_TEMPORAL_DRY_RUN='1'),capture_output=True,text=True,check=True)
    assert 'frozen_weights=true refit_prior=false unused_windows=170-190,210-230' in r.stdout
    assert 'euler=64,128,256 heun=32,64' in r.stdout
    assert 'working_arrays=scratch' in r.stdout
    assert 'max_job_minutes=10 max_gpu_hours=0.1666666667' in r.stdout


def test_full_assessment_plumbing_keeps_models_frozen(tmp_path,monkeypatch):
    import sys
    import assess_frozen_temporal as module
    from model import FlowNet
    from preconditioned_coarse import encode
    from refinement import spectrum,high
    from coarse_null import features
    torch.set_num_threads(1);rng=np.random.default_rng(7);n=8
    coarse=tmp_path/'coarse';prepared=tmp_path/'codec';assessment=tmp_path/'assessment';coarse.mkdir();prepared.mkdir();assessment.mkdir()
    cm=dict(shape=[8,8],channels=['u','v','w']);cn=dict(mean=[0.,0.,0.],std=[1.,1.,1.],manifest_sha256=digest(cm));(coarse/'manifest.json').write_text(json.dumps(cm));(coarse/'normalization.json').write_text(json.dumps(cn))
    for split in ['train','val']:np.save(coarse/f'{split}.npy',rng.normal(size=(2,3,8,8)).astype('float32'))
    k=np.fft.fftfreq(n)*n;mask=np.hypot(k[:,None],k[None,:])<n/2;mask[0,0]=False;root=np.zeros((8,8,3,3),dtype='complex128')
    for i in range(3):root[:,:,i,i]=mask*.03
    inverse=np.linalg.pinv(root);np.savez(prepared/'codec.npz',root=root,inverse=inverse,training_plane_means=np.zeros((2,3)))
    for split in ['train','val']:np.save(prepared/f'{split}.npy',encode(np.load(coarse/f'{split}.npy'),inverse).astype('float32'))
    meta=dict(manifest=cm,normalization=cn,source_manifest_sha256=digest(cm),source_array_sha256={s:file_hash(coarse/f'{s}.npy') for s in ['train','val']},latent_array_sha256={s:file_hash(prepared/f'{s}.npy') for s in ['train','val']},codec_sha256=file_hash(prepared/'codec.npz'));(prepared/'metadata.json').write_text(json.dumps(meta))
    cfg=dict(channels=3,width=4,normalization='group',padding='circular');paths=[]
    for s in [42,43,44]:
        path=tmp_path/f'coarse{s}.pt';torch.save(dict(args=dict(seed=s),metadata=meta,history=[dict(step=1000)],config=cfg,model=FlowNet(**cfg).state_dict()),path);paths.append(dict(path=str(path),seed=s,kind='centered_fourier_preconditioned_flow',training_update=1000,sha256=file_hash(path)))
    diagnostic=tmp_path/'final42.pt';ck=torch.load(paths[0]['path'],weights_only=False);ck['history'][-1]['step']=5000;torch.save(ck,diagnostic)
    refiner=tmp_path/'refiner.pt';rcfg=dict(cfg,context_channels=3);norm=dict(mean=[0.,0.,0.],std=[1.,1.,1.]);torch.save(dict(config=rcfg,model=FlowNet(**rcfg).state_dict(),normalization=norm),refiner)
    frozen=dict(fine_manifest_sha256='fine',coarse_manifest_sha256=digest(cm),prepared_codec=str(prepared),prepared_codec_sha256=file_hash(prepared/'codec.npz'),refiner_checkpoint=str(refiner),refiner_sha256=file_hash(refiner),coarse_checkpoints=paths);fp=tmp_path/'frozen.json';fp.write_text(json.dumps(frozen))
    windows=[dict(label='a',planes=2,requested_window=[170,190],snapshots=[dict(time=180)]),dict(label='b',planes=2,requested_window=[210,230],snapshots=[dict(time=220)])];plan=dict(kind='unused_temporal_assessment',source_manifest_sha256='fine',source_shape=[32,32],source_spacing=.1,slice_indices=[0,16],channels=['u','v','w'],windows=windows);(assessment/'assessment-plan.json').write_text(json.dumps(plan));prep=dict(plan_sha256=digest(plan),fine_shape=[32,32],coarse_shape=[8,8],windows=[])
    for w in windows:
        folder=assessment/w['label'];folder.mkdir();np.save(folder/'fine-physical.npy',rng.normal(size=(2,3,32,32)).astype('float32'));np.save(folder/'coarse-physical.npy',rng.normal(size=(2,3,8,8)).astype('float32'));prep['windows'].append(dict(label=w['label'],fine_array_sha256=file_hash(folder/'fine-physical.npy'),coarse_array_sha256=file_hash(folder/'coarse-physical.npy')))
    (assessment/'preparation.json').write_text(json.dumps(prep));ref=np.load(coarse/'val.npy');fine=np.load(assessment/'a/fine-physical.npy');res=high(torch.tensor(fine),8).numpy();base=dict(plan=frozen,coarse_reference_features=features(ref),coarse_reference_spectrum=spectrum(ref).tolist(),models=[dict(coarse_kind='centered_fourier_preconditioned_flow',coarse_training_seed=42,fine_samples=2,fine_spectrum=spectrum(fine).tolist(),residual=dict(generated_residual_spectrum=spectrum(res).tolist()))]);bp=tmp_path/'baseline.json';bp.write_text(json.dumps(base))
    before={p['path']:file_hash(p['path']) for p in paths}
    # Solver mathematics is tested separately; this checks full IO/provenance,
    # batching, reference separation and physical conditional inference wiring.
    monkeypatch.setattr(module,'sample_latent',lambda model,noise,steps,method:project(noise))
    out=tmp_path/'out';monkeypatch.setattr(sys,'argv',['assess_frozen_temporal.py','--assessment',str(assessment),'--frozen-plan',str(fp),'--baseline-report',str(bp),'--coarse-data',str(coarse),'--seed42-final',str(diagnostic),'--seed42-final-sha',file_hash(diagnostic),'--out',str(out),'--samples','2'])
    module.main();report=json.loads((out/'assessment.json').read_text())
    assert len(report['coarse_sampler_cases'])==20 and len(report['conditional_windows'])==2
    assert all(len(w['samples'])==2 for w in report['conditional_windows'])
    assert before=={p['path']:file_hash(p['path']) for p in paths}
    assert not (coarse/'test.npy').exists()
