"""CPU audit of phase organization in checksummed pipeline coarse samples."""
import argparse
import json
from pathlib import Path
import numpy as np
from coarse_null import features
from phase_surrogate import scramble,per_plane
from prepare_coarse import file_hash
from run import write


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pipeline',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    path=Path(a.pipeline);d=json.loads(path.read_text());rows=[]
    for model in d['models']:
        kind=model['coarse_kind'];seed=model['coarse_training_seed'];source=path.parent/f'coarse-{kind}-{seed}.npy'
        if file_hash(source)!=model['coarse_array_sha256']:raise ValueError('Generated arrays changed')
        raw=np.load(source).astype('float64');phase=np.stack([scramble(x,13200+i) for i,x in enumerate(raw)])
        actual=features(raw)
        for r in actual['increments']:
            for axis in [0,1]:
                if not np.allclose(actual['increments'][r][axis]['flatness'],model['coarse_features']['increments'][r][axis]['flatness'],rtol=1e-5,atol=1e-5):raise ValueError('Saved field feature mismatch')
        rows.append(dict(kind=kind,training_seed=seed,source_sha256=file_hash(source),generated_features=actual,surrogate_features=features(phase),generated_per_plane_x_increment1_flatness=per_plane(raw),surrogate_per_plane_x_increment1_flatness=per_plane(phase)))
    report=dict(pipeline_sha256=file_hash(path),source_manifest_sha256=d['plan']['coarse_manifest_sha256'],rows=rows,warning='Generated-field phase control only; means and per-plane spectra are retained. Same validation split and trained seeds; not independent test performance.')
    write(a.out,report)
    for r in rows:print(r['kind'],r['training_seed'],r['generated_per_plane_x_increment1_flatness']['mean'],r['surrogate_per_plane_x_increment1_flatness']['mean'])


if __name__=='__main__':main()
