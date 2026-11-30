"""Audit all declared arm/seed metrics and plot a paired Gaussian-bridge screen."""
import argparse
import json
from pathlib import Path
import numpy as np
from gaussian_bridge_screen import ARMS
from prepare_coarse import file_hash


def summarize(d):
    rows=d['rows'];seeds=d['args']['seeds']
    if {(r['arm'],r['training_seed']) for r in rows}!={(a,s) for a in ARMS for s in seeds} or len(rows)!=len(ARMS)*len(seeds):raise ValueError('Incomplete or duplicate screen')
    for s in seeds:
        group=[r for r in rows if r['training_seed']==s]
        if len({(r['training_schedule_sha256'],r['final_torch_rng_sha256']) for r in group})!=1:raise ValueError('Unmatched training draws')
    arms={}
    baseline={r['training_seed']:r for r in rows if r['arm']=='standard'}
    for arm in ARMS:
        group=[r for r in rows if r['arm']==arm]
        mean={k:float(np.mean([r[k] for r in group])) for k in ['shell1_ratio','spectrum_l1','flatness_error','training_seconds']}
        improved=sum(r['spectrum_l1']<baseline[r['training_seed']]['spectrum_l1'] for r in group)
        base_l1=np.mean([r['spectrum_l1'] for r in baseline.values()]);base_flat=np.mean([r['flatness_error'] for r in baseline.values()])
        mean.update(seeds_with_better_spectrum=improved,promising_for_confirmation=bool(arm!='standard' and mean['spectrum_l1']<base_l1 and mean['flatness_error']<=base_flat and improved>=2))
        arms[arm]=mean
    compact=[{k:r[k] for k in ['arm','training_seed','shell1_ratio','spectrum_l1','flatness_error','training_seconds','checkpoint_sha256','generated_array_sha256','per_plane_flatness','phase_per_plane_flatness']} for r in rows]
    return dict(arms=arms,rows=compact,gaussian_flatness_error=d['gaussian_flatness_error'],codec_sha256=d['codec_sha256'],manifest_sha256=d['manifest_sha256'],warning=d['warning'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',required=True);p.add_argument('--out',required=True);p.add_argument('--figure',required=True);a=p.parse_args()
    d=json.loads(Path(a.report).read_text());s=summarize(d);s['report_sha256']=file_hash(a.report);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'verified-screen.json').write_text(json.dumps(s,indent=2)+'\n')
    lines=['# Analytic Gaussian bridge screen','',s['warning'],'','| Arm | Seed | First shell / real | Spectrum L1 | Flatness error |','|---|---:|---:|---:|---:|']
    for r in s['rows']:lines.append(f'| {r["arm"]} | {r["training_seed"]} | {r["shell1_ratio"]:.3f} | {r["spectrum_l1"]:.3f} | {r["flatness_error"]:.3f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained');colors=['#0072B2','#D55E00','#009E73'];seeds=d['args']['seeds'];x=np.arange(len(seeds))
    labels=['Standard','Zero head','Gaussian bridge + zero head']
    for ax,key,title in zip(axs[0],['shell1_ratio','flatness_error'],['Large-scale energy','Higher-order structure']):
        for j,(arm,color,label) in enumerate(zip(ARMS,colors,labels)):
            rows=sorted([r for r in s['rows'] if r['arm']==arm],key=lambda r:r['training_seed']);ax.bar(x+(j-1)*.23,[r[key] for r in rows],width=.22,label=label,color=color)
        ax.set(xticks=x,xticklabels=seeds,xlabel='Matched training seed',ylabel='First-shell energy / real' if key=='shell1_ratio' else 'Relative increment-flatness error',title=title)
        ax.axhline(1 if key=='shell1_ratio' else s['gaussian_flatness_error'],ls='--',color='black',lw=1)
    axs[0,0].legend(fontsize=8,loc='lower left')
    axs[0,1].text(.04,.93,'Dashed: matched Gaussian control',transform=axs[0,1].transAxes,fontsize=9)
    ax=axs[1,0]
    for arm,color,label in zip(ARMS,colors,labels):
        rows=[r for r in s['rows'] if r['arm']==arm];ax.scatter([r['spectrum_l1'] for r in rows],[r['flatness_error'] for r in rows],color=color,label=label)
        for r in rows:ax.annotate(str(r['training_seed']),(r['spectrum_l1'],r['flatness_error']),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Spectrum L1 error (lower is better)',ylabel='Increment-flatness error (lower is better)',title='Check both errors before claiming improvement');ax.legend(fontsize=8)
    ax=axs[1,1]
    for arm,color,label in zip(ARMS,colors,labels):
        rows=[r for r in s['rows'] if r['arm']==arm]
        actual=np.mean([r['per_plane_flatness']['mean'] for r in rows],axis=0);phase=np.mean([r['phase_per_plane_flatness']['mean'] for r in rows],axis=0)
        ax.plot(np.arange(3),actual,'o-',color=color,label=label);ax.plot(np.arange(3),phase,':',color=color)
    ax.set(xticks=np.arange(3),xticklabels=['u','v','w'],ylabel='Mean per-plane one-cell x-increment flatness',title='Solid: learned fields; dotted: phase control');ax.axhline(3,color='black',lw=1,ls='--')
    fig.suptitle('Matched 1,000-update training: fixed prior, Heun32, original validation only')
    path=Path(a.figure);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=150);plt.close(fig)
    print(json.dumps(s['arms'],indent=2))


if __name__=='__main__':main()
