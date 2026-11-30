"""Descriptive cached-data audit of a factorized plane-mean/fluctuation prior."""
import argparse
import json
from pathlib import Path
import numpy as np
from data import digest
from prepare_coarse import file_hash


def correlation(a,b):
    a=np.asarray(a)-np.mean(a);b=np.asarray(b)-np.mean(b);den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/den) if den>1e-20 else None


def audit(raw,plane_count):
    if raw.ndim!=4 or len(raw)%plane_count or not np.isfinite(raw).all():raise ValueError('Invalid snapshot/plane groups')
    means=raw.mean((-2,-1));fluct=raw-means[:,:,None,None]
    me=.5*np.sum(means**2,axis=1);fe=.5*np.sum((fluct**2).mean((-2,-1)),axis=1)
    m=me.reshape(-1,plane_count);f=fe.reshape(-1,plane_count)
    if len(m)<3:raise ValueError('At least three snapshots required')
    shifted=[correlation(np.roll(m,k,axis=0).ravel(),f.ravel()) for k in range(1,len(m))]
    return dict(planes=len(raw),snapshots=len(m),mean_energy_mean=float(me.mean()),fluctuation_energy_mean=float(fe.mean()),mean_energy_std=float(me.std()),fluctuation_energy_std=float(fe.std()),total_energy_std=float((me+fe).std()),independent_same_marginals_total_energy_std=float(np.sqrt(me.var()+fe.var())),plane_mean_mean=means.mean(0).tolist(),plane_mean_std=means.std(0).tolist(),plane_mean_energy_vs_fluctuation_energy_correlation=correlation(me,fe),snapshot_average_energy_correlation=correlation(m.mean(1),f.mean(1)),circular_time_shift_correlation_quantiles=np.quantile(shifted,[.05,.5,.95]).tolist(),snapshot_mean_energy_lag1_correlation=correlation(m.mean(1)[:-1],m.mean(1)[1:]),snapshot_fluctuation_energy_lag1_correlation=correlation(f.mean(1)[:-1],f.mean(1)[1:]),per_plane_mean_energy=me.tolist(),per_plane_fluctuation_energy=fe.tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arrays',required=True);p.add_argument('--metadata',required=True);p.add_argument('--out',required=True);p.add_argument('--figure');a=p.parse_args();meta=json.loads(Path(a.metadata).read_text());manifest=meta['manifest'];norm=meta['normalization']
    if digest(manifest)!=meta['source_manifest_sha256'] or norm['manifest_sha256']!=digest(manifest):raise ValueError('Metadata mismatch')
    mu=np.array(norm['mean'])[None,:,None,None];sd=np.array(norm['std'])[None,:,None,None];result={}
    for split in ['train','val']:
        path=Path(a.arrays)/f'{split}.npy'
        if file_hash(path)!=meta['source_array_sha256'][split]:raise ValueError('Source field hash mismatch')
        raw=np.load(path).astype('float64')*sd+mu
        if len(raw)!=sum(r['split']==split for r in manifest['snapshots'])*len(manifest['slice_indices']):raise ValueError('Unexpected plane order/count')
        result[split]=audit(raw,len(manifest['slice_indices']))
    report=dict(source_manifest_sha256=meta['source_manifest_sha256'],source_array_sha256=meta['source_array_sha256'],splits=result,source_sha256=file_hash(__file__),warning='Descriptive energy dependence only; small correlation does not establish independence. Circular time shifts preserve z grouping but are not a calibrated null under temporal dependence/nonstationarity. No p-values, iid confidence intervals, test fields, training or prior refits. Means and fluctuations are computed from the same plane; any observed relation does not identify a causal mechanism.')
    dest=Path(a.out);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(report,indent=2)+'\n')
    for split,r in result.items():print(split,{k:v for k,v in r.items() if not k.startswith('per_plane_')})
    if a.figure:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        for ax,(split,r),color in zip(axes,result.items(),['#0072B2','#D55E00']):
            ax.scatter(r['per_plane_mean_energy'],r['per_plane_fluctuation_energy'],s=12,alpha=.55,color=color)
            corr=r['plane_mean_energy_vs_fluctuation_energy_correlation']
            excess=100*(r['independent_same_marginals_total_energy_std']/r['total_energy_std']-1)
            ax.set(xlabel='Plane mean-flow energy (dataset units²)',ylabel='Centered fluctuation energy (dataset units²)',title=f'{split}: {r["planes"]} planes, r={corr:.3f}')
            ax.text(.97,.97,f'Same marginals, independent pairing:\n{excess:.1f}% wider total-energy standard deviation',ha='right',va='top',transform=ax.transAxes,fontsize=9)
        fig.suptitle('Mean and fluctuation energies are coupled in the real data')
        target=Path(a.figure);target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,dpi=150);plt.close(fig)


if __name__=='__main__':main()
