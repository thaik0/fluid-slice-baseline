import json
import numpy as np
import torch
from data import digest
from gaussian_bridge_screen import gaussian_velocity,make_model,main
from preconditioned_coarse import project,generate,prepare


def test_gaussian_bridge_conditional_moment_and_identity_transport():
    torch.set_num_threads(1);torch.manual_seed(7)
    z=project(torch.randn(8000,1,4,4,dtype=torch.float64));target=project(torch.randn_like(z))
    for t in [.2,.5,.8]:
        x=(1-t)*z+t*target;res=target-z-gaussian_velocity(x,t)
        assert abs(float((res*x).mean()))<.015
    config=dict(channels=3,width=4,normalization='group',padding='circular')
    torch.manual_seed(42);standard=make_model(config,'standard','cpu');state=torch.get_rng_state()
    torch.manual_seed(42);zero=make_model(config,'zero-head','cpu');assert torch.equal(torch.get_rng_state(),state)
    torch.manual_seed(42);bridge=make_model(config,'bridge-zero-head','cpu');assert torch.equal(torch.get_rng_state(),state)
    for key,value in standard.state_dict().items():
        if not key.startswith('out.'):assert torch.equal(value,bridge.state_dict()[key]) and torch.equal(value,zero.state_dict()[key])
    noise=project(torch.randn(2,3,8,8));torch.testing.assert_close(zero(noise,.2),torch.zeros_like(noise))
    torch.testing.assert_close(bridge(noise,.2),gaussian_velocity(noise,.2))
    torch.testing.assert_close(generate(bridge,noise,32,'heun'),noise,atol=1e-3,rtol=1e-3)


def test_matched_three_arm_training_and_phase_screen(tmp_path,monkeypatch):
    import sys
    torch.set_num_threads(1);rng=np.random.default_rng(9);data=tmp_path/'source';data.mkdir()
    m=dict(data_kind='fourier_coarsened_prepared_planes',shape=[16,16],spacing=.2,channels=['u','v','w'])
    norm=dict(mean=[1.,2.,3.],std=[2.,3.,4.],manifest_sha256=digest(m))
    (data/'manifest.json').write_text(json.dumps(m));(data/'normalization.json').write_text(json.dumps(norm))
    for split,count in [('train',8),('val',3)]:np.save(data/f'{split}.npy',rng.normal(size=(count,3,16,16)).astype('float32'))
    prepared=tmp_path/'prepared';prepare(data,prepared);out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['gaussian_bridge_screen.py','--data',str(data),'--prepared',str(prepared),'--out',str(out),'--updates','2','--samples','2','--width','4','--seeds','42'])
    main();d=json.loads((out/'screen.json').read_text());assert len(d['rows'])==3
    assert len({(r['training_schedule_sha256'],r['final_torch_rng_sha256']) for r in d['rows']})==1
    for r in d['rows']:
        assert np.isfinite([r['shell1_ratio'],r['spectrum_l1'],r['flatness_error']]).all()
        assert 'phase_per_plane_flatness' in r and r['nfe']==64
    assert not (data/'test.npy').exists()
    from collect_gaussian_bridge import summarize
    import pytest
    assert len(summarize(d)['arms'])==3
    d['rows'][1]['training_schedule_sha256']='changed'
    with pytest.raises(ValueError,match='Unmatched'):summarize(d)


def test_bridge_job_has_a_single_bounded_allocation():
    import os,subprocess
    from pathlib import Path
    r=subprocess.run(['bash','scripts/gaussian_bridge.slurm'],cwd=Path(__file__).resolve().parents[1],env=dict(os.environ,BRIDGE_DRY_RUN='1'),capture_output=True,text=True,check=True)
    assert 'arms=standard,zero-head,bridge-zero-head seeds=42,43,44 updates_each=1000' in r.stdout
    assert 'max_minutes=10 max_gpu_hours=0.1666666667 retries=none' in r.stdout
