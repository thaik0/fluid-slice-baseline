"""Audit the fixed preconditioned coarse screen against its matched Gaussian prior."""
import argparse
import json
from pathlib import Path
import numpy as np
from prepare_coarse import file_hash
from run import write


def flatness_error(generated,reference):
    errors=[]
    if generated['increments'].keys()!=reference['increments'].keys():raise ValueError('Increment grids differ')
    for r in reference['increments']:
        for g,t in zip(generated['increments'][r],reference['increments'][r]):
            target=np.array(t['flatness']);value=np.array(g['flatness'])
            if not np.isfinite(value).all() or np.any(target<=0):raise ValueError('Invalid flatness')
            errors.extend((abs(value-target)/target).tolist())
    return float(np.mean(errors))


def collect(run):
    run=Path(run);rows=[];signature=None;prior=None
    for seed in [42,43,44]:
        t=json.loads((run/f'seed-{seed}/train/training.json').read_text())
        if t['args']['seed']!=seed or t['history'][-1]['step']!=5000:raise ValueError('Incomplete/mismatched training')
        for update in [1000,3000,5000]:
            path=run/f'seed-{seed}/eval-{update}/evaluation.json';d=json.loads(path.read_text())
            if d['training_seed']!=seed or d['training_update']!=update or d['args']['samples']!=32 or d['args']['steps']!=64:raise ValueError('Mismatched screen arm')
            if file_hash(path.parent/'generated.npy')!=d['generated_array_sha256']:raise ValueError('Generated arrays changed')
            key=(d['codec_sha256'],d['source_manifest_sha256'],d['reference_features'])
            if signature is None:signature=key;prior=d['gaussian_features']
            elif key!=signature or d['gaussian_features']!=prior:raise ValueError('Unmatched codec/reference/Gaussian noise')
            for k in ['plane_mean_mean','plane_mean_std']:
                if not np.allclose(d['generated_features'][k],d['gaussian_features'][k],atol=1e-7,rtol=1e-7):raise ValueError('Mean prior differs unexpectedly')
            rows.append(dict(training_seed=seed,training_update=update,training_seconds=t['seconds'],shell1_ratio=d['shell_ratio_1_16'][0],spectrum_l1=d['spectrum_relative_l1'],gaussian_spectrum_l1=d['gaussian_spectrum_relative_l1'],generated_flatness_error=flatness_error(d['generated_features'],d['reference_features']),gaussian_flatness_error=flatness_error(d['gaussian_features'],d['reference_features']),generated_increment1_x=d['generated_features']['increments']['1'][1]['flatness'],gaussian_increment1_x=d['gaussian_features']['increments']['1'][1]['flatness'],checkpoint_sha256=d['checkpoint_sha256']))
    return dict(rows=rows,codec_sha256=signature[0],source_manifest_sha256=signature[1],reference_features=signature[2],warning='Exploratory validation screen. Mean prior and mode covariance are training-fitted properties, not learned achievements. Flatness score is mean relative error over declared separations/axes/components; no automatic checkpoint selection or downstream training.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=collect(a.run);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);write(out/'preconditioned-summary.json',d)
    lines=['# Preconditioned coarse screen','',d['warning'],'','| Seed | Updates | Shell1 / real | Spectrum L1 | Increment-flatness error | Matched Gaussian flatness error |','|---|---|---|---|---|---|']
    for r in d['rows']:lines.append(f'| {r["training_seed"]} | {r["training_update"]} | {r["shell1_ratio"]:.3f} | {r["spectrum_l1"]:.3f} | {r["generated_flatness_error"]:.3f} | {r["gaussian_flatness_error"]:.3f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n');print((out/'summary.md').read_text())


if __name__=='__main__':main()
