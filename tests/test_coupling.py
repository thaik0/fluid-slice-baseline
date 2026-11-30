import numpy as np
import pytest
from coupling import energy_alignment


def test_alignment_distinguishes_phase_structure_at_same_spectrum():
    n=128;x=np.arange(n)*2*np.pi/n
    coarse=np.broadcast_to(np.cos(x),(3,n,n)).copy()
    residual=np.broadcast_to((1+.8*np.sin(x)**2)*np.cos(40*x),(3,n,n)).copy()
    a=energy_alignment(coarse,residual,2*np.pi/n,8)
    b=energy_alignment(np.roll(coarse,n//4,axis=-1),residual,2*np.pi/n,8)
    assert a['gradient_energy_envelope_correlation']>.99
    assert b['gradient_energy_envelope_correlation']<-.99
    assert energy_alignment(np.ones_like(coarse),residual,1,8)['gradient_energy_envelope_correlation'] is None
    with pytest.raises(ValueError):energy_alignment(coarse,residual[:,:4],1)


def test_coupling_launcher_is_capped_and_evaluation_only():
    import os,subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    r=subprocess.run(['bash','scripts/refinement_coupling.slurm'],cwd=root,env=dict(os.environ,REFINEMENT_COUPLING_DRY_RUN='1'),capture_output=True,text=True,check=True)
    assert 'evaluation_only=true checkpoint=3000 euler_steps=64 fresh_contexts=32 shuffled_subset=32' in r.stdout
    assert 'max_job_minutes=5 max_job_gpu_hours=0.0833333333' in r.stdout
