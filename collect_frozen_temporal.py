"""Summarize the frozen later-window assessment without selecting new weights."""
import argparse
import json
from pathlib import Path
import numpy as np
from prepare_coarse import file_hash


def summarize(d):
    rows=[]
    for case in d['coarse_sampler_cases']:
        for m in case['metrics']:
            rows.append(dict(seed=case['training_seed'],update=case['training_update'],primary=case['primary'],method=case['method'],steps=case['steps'],nfe=case['nfe'],**m))
    windows=[]
    for w in d['reference_windows']:
        s=np.array([r['spectrum'][1] for r in w['snapshot_groups']])
        windows.append(dict(label=w['label'],planes=w['planes'],snapshots=len(s),shell1_relative_to_original_val=w['shell1_relative_to_original_val'],snapshot_shell1_min=float(s.min()),snapshot_shell1_max=float(s.max()),snapshot_shell1_lag1_correlation=float(np.corrcoef(s[:-1],s[1:])[0,1])))
    conditional=[]
    for w in d['conditional_windows']:
        r=w['residual']
        conditional.append(dict(label=w['label'],contexts=len(w['samples']),residual_energy_ratio=r['residual_energy_ratio'],residual_spectrum_l1=r['residual_spectrum_relative_l1'],real_alignment=float(np.mean([s['real_alignment']['gradient_energy_envelope_correlation'] for s in w['samples']])),generated_alignment=float(np.mean([s['generated_alignment']['gradient_energy_envelope_correlation'] for s in w['samples']])),max_low_error=max(s['max_normalized_low_error'] for s in w['samples'])))
    return dict(reference_windows=windows,sampler_metrics=rows,conditional_windows=conditional,warning=d['warning'],interpretation='Descriptive results from one simulation trajectory. Four z planes share each snapshot. Selected snapshots are temporally correlated; no iid confidence intervals or independence claim. Future windows become assessment/validation data after this analysis, not untouched final tests.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',required=True);p.add_argument('--ledger',required=True);p.add_argument('--out',required=True);p.add_argument('--figure',required=True);a=p.parse_args()
    d=json.loads(Path(a.report).read_text());s=summarize(d);s['report_sha256']=file_hash(a.report);s['ledger']=json.loads(Path(a.ledger).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'verified-assessment.json').write_text(json.dumps(s,indent=2)+'\n')
    lines=['# Frozen temporal and sampler assessment','',s['interpretation'],'','| Seed / updates | Solver | NFE | First shell / original val | Spectrum L1 | Flatness error |','|---|---|---:|---:|---:|---:|']
    for r in s['sampler_metrics']:
        if r['reference']=='original-val' and (r['method'],r['steps']) in [('euler',64),('heun',32),('heun',64)]:lines.append(f'| {r["seed"]} / {r["update"]} | {r["method"]}{r["steps"]} | {r["nfe"]} | {r["shell1_ratio"]:.3f} | {r["spectrum_l1"]:.3f} | {r["flatness_error"]:.3f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained');colors=['#0072B2','#D55E00','#009E73'];x=np.arange(3)
    ax=axs[0,0]
    for offset,(method,steps),color in zip([-.22,0,.22],[('euler',64),('heun',32),('heun',64)],colors):
        values=[next(r['shell1_ratio'] for r in s['sampler_metrics'] if r['primary'] and r['seed']==seed and r['reference']=='original-val' and r['method']==method and r['steps']==steps) for seed in [42,43,44]]
        ax.bar(x+offset,values,width=.21,color=color,label=f'{method.capitalize()} {steps} ({steps*(2 if method=="heun" else 1)} NFE)')
    ax.axhline(1,color='black',ls='--',lw=1);ax.set(xticks=x,xticklabels=['42','43','44'],xlabel='Coarse training seed, frozen 1,000 updates',ylabel='First-shell energy / original validation',ylim=(0,1.2),title='Heun helps; seed 42 remains deficient');ax.legend(fontsize=8,loc='lower right')
    ax=axs[0,1]
    for i,ref in enumerate(['original-val','future-170-190','future-210-230']):
        rows=[r for r in s['sampler_metrics'] if r['primary'] and r['reference']==ref and r['method']=='euler' and r['steps']==64]
        ax.plot(x,[r['flatness_error'] for r in rows],'o-',color=colors[i],label=ref)
        ax.axhline(rows[0]['gaussian_flatness_error'],color=colors[i],ls=':',alpha=.7)
    ax.set(xticks=x,xticklabels=['42','43','44'],xlabel='Coarse training seed',ylabel='Mean relative increment-flatness error',title='Higher-order gain transfers to later times',ylim=(0,.3));ax.legend(fontsize=8);ax.text(.04,.92,'Dotted: matched Gaussian control',transform=ax.transAxes,fontsize=8)
    ax=axs[1,0]
    old=d['reference_windows'][0]['coarse_spectrum'][1]/d['reference_windows'][0]['shell1_relative_to_original_val']
    for w,color in zip(d['reference_windows'],colors):ax.plot([r['time'] for r in w['snapshot_groups']],[r['spectrum'][1]/old for r in w['snapshot_groups']],'o-',ms=3,color=color,label=w['label'])
    ax.axhline(1,color='black',ls='--',lw=1);ax.set(xlabel='Simulation time',ylabel='Snapshot first-shell energy / original val mean',title='Reference averages conceal temporal variation');ax.legend(fontsize=8)
    ax=axs[1,1];x=np.arange(2)
    ax.bar(x-.18,[r['real_alignment'] for r in s['conditional_windows']],.35,color='black',label='Real detail')
    ax.bar(x+.18,[r['generated_alignment'] for r in s['conditional_windows']],.35,color=colors[0],label='Frozen refiner detail')
    ax.set(xticks=x,xticklabels=['170–190','210–230'],xlabel='Real coarse conditioning window (16 fields each)',ylabel='Coarse-gradient / detail-energy alignment',ylim=(0,1),title='Conditional transfer works with a remaining gap');ax.legend(fontsize=8)
    fig.suptitle('Frozen weights, training-only priors, unused temporal assessment windows',fontsize=13)
    path=Path(a.figure);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=150);plt.close(fig)
    print(json.dumps(dict(report_sha256=s['report_sha256'],reference_windows=s['reference_windows'],conditional_windows=s['conditional_windows']),indent=2))


if __name__=='__main__':main()
