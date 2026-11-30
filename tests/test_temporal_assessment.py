import json
import numpy as np
import pytest
import xarray as xr
from temporal_assessment import select,extract
from data import digest


def source():
    return dict(shape=[32,32],spacing=.2,channels=['u','v','w'],dims=['time','z','y','x'],slice_indices=[0,16],minimum_time_gap=10,snapshots=[dict(file='old.nc',time_index=i,time=t,split=s) for i,(t,s) in enumerate([(40,'train'),(110,'val'),(150,'test')])],selection=dict(summaries={s:dict(requested_window=w) for s,w in [('train',[40,100]),('val',[110,130]),('test',[140,160])]}))


def inventory():
    return [dict(file='new.nc',sizes=dict(time=2,x=32,y=32,z=32),time=[180.,220.])]


def test_plan_excludes_entire_original_windows_and_guard_and_uses_time_bins():
    m=source();p=select(inventory(),m,[('a',170,190),('b',210,230)],1)
    assert p['source_manifest_sha256']==digest(m) and [w['snapshots'][0]['time'] for w in p['windows']]==[180,220]
    assert all(w['planes']==2 for w in p['windows'])
    for bounds in [[('bad',150,170)],[('bad',160,180)],[('bad',110,120)]]:
        with pytest.raises(ValueError,match='original interval'):select(inventory(),m,bounds,1)
    with pytest.raises(ValueError,match='Empty'):select(inventory(),m,[('bad',170,190)],2)
    with pytest.raises(ValueError,match='Unsafe'):select([dict(inventory()[0],file='../bad.nc')],m,[('a',170,190)],1)


def test_raw_export_retains_geometry_without_reading_old_fields_or_refitting(tmp_path):
    m=source();coords=np.arange(32)*.2+.1
    # Original file supplies only coordinate metadata, no velocity fields.
    xr.Dataset(coords=dict(time=[40,110,150],x=coords,y=coords,z=coords)).to_netcdf(tmp_path/'old.nc')
    x,y,z=np.meshgrid(np.arange(32)*2*np.pi/32,np.arange(32)*2*np.pi/32,np.arange(32)*2*np.pi/32,indexing='ij')
    base=np.sin(x)+.3*np.cos(2*y)+.2*np.sin(7*x)+.1*np.cos(z)
    values=np.stack([base+5,base+6]).astype('float32')
    xr.Dataset({c:(('time','x','y','z'),values+i) for i,c in enumerate(['u','v','w'])},coords=dict(time=[180.,220.],x=coords,y=coords,z=coords)).to_netcdf(tmp_path/'new.nc')
    p=select(inventory(),m,[('a',170,190),('b',210,230)],1);out=tmp_path/'out';extract(tmp_path,p,out,8)
    fine=np.load(out/'a/fine-physical.npy');coarse=np.load(out/'a/coarse-physical.npy')
    assert fine.shape==(2,3,32,32) and coarse.shape==(2,3,8,8)
    np.testing.assert_allclose(fine[0,0],values[0,:,:,0].T,atol=0)
    np.testing.assert_allclose(fine.mean((-2,-1)),coarse.mean((-2,-1)),atol=1e-6)
    assert not (out/'normalization.json').exists() and not (out/'test.npy').exists()
    report=json.loads((out/'preparation.json').read_text());assert max(w['max_relative_common_shell_error_before_storage'] for w in report['windows'])<1e-8
    with pytest.raises(ValueError,match='fresh'):extract(tmp_path,p,out,8)


def test_cpu_preparation_does_not_reserve_a_gpu():
    import os,subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    r=subprocess.run(['bash','scripts/temporal_prepare.slurm'],cwd=root,env=dict(os.environ,TEMPORAL_PREP_DRY_RUN='1'),capture_output=True,text=True,check=True)
    assert 'cpu_only=true gpus=0' in r.stdout and 'max_job_minutes=10' in r.stdout
