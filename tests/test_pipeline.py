from argparse import Namespace
import json
import numpy as np
import pytest
import torch
from data import digest
from model import FlowNet
from prepare_coarse import downsample,file_hash
from evaluate_pipeline import preflight,physical_context,evaluate


def test_physical_context_converts_normalizations_and_retains_phase():
    c=8;n=32;x=np.arange(c)*2*np.pi/c
    coarse=np.broadcast_to(5+np.cos(x+.3),(1,3,c,c)).copy()
    norm=dict(mean=[1,2,3],std=[2,3,4]);context,raw=physical_context(coarse,n,norm)
    expected=np.broadcast_to(5+np.cos(np.arange(n)*2*np.pi/n+.3),(1,3,n,n))
    np.testing.assert_allclose(raw,expected,atol=1e-13)
    np.testing.assert_allclose(context*np.array(norm['std'])[None,:,None,None]+np.array(norm['mean'])[None,:,None,None],raw,atol=3e-7)


def test_saved_pipeline_smoke_and_checkpoint_data_rejection(tmp_path):
    torch.set_num_threads(1);rng=np.random.default_rng(5);fine=tmp_path/'fine';coarse=tmp_path/'coarse';fine.mkdir();coarse.mkdir()
    m=dict(shape=[32,32],channels=['u','v','w'],spacing=.1,slice_indices=[0],snapshots=[dict(split='train',time=0),dict(split='val',time=10),dict(split='val',time=11)])
    norm=dict(mean=[1.,2.,3.],std=[2.,3.,4.],manifest_sha256=digest(m))
    (fine/'manifest.json').write_text(json.dumps(m));(fine/'normalization.json').write_text(json.dumps(norm))
    for split,count in [('train',1),('val',2)]:np.save(fine/f'{split}.npy',rng.normal(size=(count,3,32,32)).astype('float32'))
    cm=dict(m,shape=[8,8],spacing=.4,data_kind='fourier_coarsened_prepared_planes',coarsening=dict(source_manifest_sha256=digest(m),source_normalization_sha256=file_hash(fine/'normalization.json'),source_array_sha256={s:file_hash(fine/f'{s}.npy') for s in ['train','val']}))
    cn=dict(mean=[.1,.2,.3],std=[1.2,1.3,1.4],manifest_sha256=digest(cm));(coarse/'manifest.json').write_text(json.dumps(cm));(coarse/'normalization.json').write_text(json.dumps(cn))
    for split in ['train','val']:
        raw=np.load(fine/f'{split}.npy')*np.array(norm['std'])[None,:,None,None]+np.array(norm['mean'])[None,:,None,None]
        small=downsample(raw,8);np.save(coarse/f'{split}.npy',((small-np.array(cn['mean'])[None,:,None,None])/np.array(cn['std'])[None,:,None,None]).astype('float32'))
    cfg=dict(channels=3,width=4,normalization='group',padding='circular');rcfg=dict(cfg,context_channels=3)
    cp=tmp_path/'coarse.pt';rp=tmp_path/'refiner.pt'
    torch.save(dict(args=dict(seed=42,patch=8),model=FlowNet(**cfg).state_dict(),config=cfg,normalization=cn,manifest=cm),cp)
    torch.save(dict(kind='real_coarse_conditional_residual',history=[dict(step=3000)],args=dict(seed=42),config=rcfg,model=FlowNet(**rcfg).state_dict(),manifest=m,coarse_manifest=cm,normalization=norm),rp)
    before=[file_hash(cp),file_hash(rp)];plan=preflight(fine,coarse,rp,[cp])
    a=Namespace(data=str(fine),coarse=str(coarse),refiner=str(rp),coarse_checkpoints=[str(cp)],out=str(tmp_path/'reports'),device='cpu',coarse_samples=2,fine_samples=2,reference_samples=0,steps=2)
    evaluate(a,plan);r=json.loads((tmp_path/'reports/pipeline.json').read_text())
    assert r['reference_indices']==[0,1]
    assert len(r['models'])==1 and len(r['models'][0]['samples'])==2
    assert max(s['max_normalized_low_mode_error'] for s in r['models'][0]['samples'])<1e-5
    assert before==[file_hash(cp),file_hash(rp)] and not (fine/'test.npy').exists()
    fs=r['models'][0]['fine_spectrum'];cs=r['models'][0]['matched_inherited_carrier_spectrum']
    np.testing.assert_allclose(fs[1:4],cs[1:4],atol=1e-6,rtol=1e-5)
    with pytest.raises(ValueError,match='Duplicate'):preflight(fine,coarse,rp,[cp,cp])
    # A second method may share the training seed, but requires its exact codec.
    from preconditioned_coarse import encode
    prepared=tmp_path/'prepared';prepared.mkdir();n=8;k=np.fft.fftfreq(n)*n
    mask=(np.hypot(k[:,None],k[None,:])<n/2);mask[0,0]=False
    root=np.zeros((n,n,3,3),dtype='complex128')
    for i in range(3):root[:,:,i,i]=mask*.01
    inverse=np.linalg.pinv(root);means=np.array([[1.,2.,3.]])
    np.savez(prepared/'codec.npz',root=root,inverse=inverse,training_plane_means=means)
    for split in ['train','val']:
        raw=np.load(coarse/f'{split}.npy')*np.array(cn['std'])[None,:,None,None]+np.array(cn['mean'])[None,:,None,None]
        np.save(prepared/f'{split}.npy',encode(raw,inverse).astype('float32'))
    meta=dict(kind='centered_fourier_preconditioned_flow',manifest=cm,normalization=cn,source_array_sha256={s:file_hash(coarse/f'{s}.npy') for s in ['train','val']},latent_array_sha256={s:file_hash(prepared/f'{s}.npy') for s in ['train','val']},codec_sha256=file_hash(prepared/'codec.npz'))
    (prepared/'metadata.json').write_text(json.dumps(meta));newcp=tmp_path/'preconditioned.pt'
    torch.save(dict(kind=meta['kind'],args=dict(seed=42),history=[dict(step=1000)],metadata=meta,model=FlowNet(**cfg).state_dict(),config=cfg),newcp)
    with pytest.raises(ValueError,match='codec required'):preflight(fine,coarse,rp,[newcp])
    mixed=preflight(fine,coarse,rp,[cp,newcp],prepared)
    a.out=str(tmp_path/'mixed');a.coarse_checkpoints=[str(cp),str(newcp)];a.coarse_seed=10200;a.residual_seed=11200
    evaluate(a,mixed);mr=json.loads((tmp_path/'mixed/pipeline.json').read_text())
    assert len(mr['models'])==2 and len(set(r['coarse_kind'] for r in mr['models']))==2
    assert all(r['samples'][0]['coarse_seed']==10200 and r['samples'][0]['residual_seed']==11200 for r in mr['models'])
    a.out=str(tmp_path/'heun');a.coarse_method='heun';a.coarse_steps=3
    evaluate(a,preflight(fine,coarse,rp,[newcp],prepared))
    hr=json.loads((tmp_path/'heun/pipeline.json').read_text())
    assert hr['args']['coarse_method']=='heun' and hr['args']['coarse_steps']==3 and hr['args']['steps']==2
    assert max(r['max_normalized_low_mode_error'] for r in hr['models'][0]['samples'])<1e-5
    ck=torch.load(cp,weights_only=False);ck['normalization']['std'][0]=99;torch.save(ck,cp)
    with pytest.raises(ValueError,match='Coarse model'):preflight(fine,coarse,rp,[cp])


def test_pipeline_launcher_budget():
    import os,subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    r=subprocess.run(['bash','scripts/pipeline_evaluation.slurm'],cwd=root,env=dict(os.environ,PIPELINE_DRY_RUN='1'),capture_output=True,text=True,check=True)
    assert 'evaluation_only=true coarse_models=3 coarse_samples_each=32 refined_samples_each=8 euler_steps=64' in r.stdout
    assert 'max_job_minutes=5 max_job_gpu_hours=0.0833333333' in r.stdout


def test_candidate_confirmation_freezes_update_and_fresh_noise_budget():
    import os,subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    r=subprocess.run(['bash','scripts/candidate_pipeline.slurm'],cwd=root,env=dict(os.environ,CANDIDATE_PIPELINE_DRY_RUN='1'),capture_output=True,text=True,check=True)
    assert 'evaluation_only=true methods=white,preconditioned coarse_models=6' in r.stdout
    assert 'fresh_noise=10200,11200 preconditioned_update=1000 max_job_minutes=5 gpus=1 max_gpu_hours=0.0833333333' in r.stdout
