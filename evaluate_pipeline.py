"""Saved coarse flow -> bandlimited physical context -> saved residual flow."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from coarse_null import features
from confirm_refinement import stats
from coupling import energy_alignment
from data import digest
from model import FlowNet,sample
from prepare_coarse import file_hash
from refinement import load_pair,low,high,upsample,generate,spectrum
from preconditioned_coarse import load as load_preconditioned, generate as generate_preconditioned, decode as decode_preconditioned
from run import seed,write

WARNING=('Exploratory end-to-end composition using saved weights. Three coarse training seeds share one refiner seed; this is not three independent pipeline replications. Real references and generated fields are unpaired. Mean/low-shell errors are inherited, not repaired by refinement. Provisional split; reserved test unopened.')


def preflight(data,coarse,refiner,checkpoints,prepared=None):
    data=Path(data);coarse=Path(coarse)
    m=json.loads((data/'manifest.json').read_text());cm=json.loads((coarse/'manifest.json').read_text())
    norm=json.loads((data/'normalization.json').read_text());cn=json.loads((coarse/'normalization.json').read_text())
    r=torch.load(refiner,map_location='cpu',weights_only=False)
    if r['kind']!='real_coarse_conditional_residual' or r['history'][-1]['step']!=3000 or r['manifest']!=m or r['coarse_manifest']!=cm or r['normalization']!=norm:raise ValueError('Refiner/data mismatch')
    coarse_rows=[];seen=set()
    for path in checkpoints:
        ck=torch.load(path,map_location='cpu',weights_only=False);s=ck['args']['seed']
        kind=ck.get('kind','white_flow')
        if kind=='centered_fourier_preconditioned_flow':
            if not prepared:raise ValueError('Preconditioned codec required')
            meta,_=load_preconditioned(coarse,prepared)
            if ck['metadata']!=meta:raise ValueError('Coarse codec/checkpoint mismatch')
            actual_norm=meta['normalization'];actual_manifest=meta['manifest'];patch=actual_manifest['shape'][0]
        elif kind=='white_flow':
            actual_norm=ck['normalization'];actual_manifest=ck['manifest'];patch=ck['args']['patch']
        else:raise ValueError('Unknown coarse checkpoint kind')
        if actual_norm!=cn or actual_manifest!=cm or patch!=cm['shape'][0] or ck['config'].get('padding')!='circular':raise ValueError('Coarse model/data mismatch')
        if (kind,s) in seen:raise ValueError('Duplicate coarse training seed')
        seen.add((kind,s));coarse_rows.append(dict(path=str(path),seed=s,kind=kind,training_update=ck.get('history',[{}])[-1].get('step'),sha256=file_hash(path),config=ck['config']))
    if not coarse_rows:raise ValueError('Need at least one coarse checkpoint')
    return dict(status='passed',fine_manifest_sha256=digest(m),coarse_manifest_sha256=digest(cm),refiner_checkpoint=str(refiner),refiner_sha256=file_hash(refiner),refiner_config=r['config'],refiner_training_seed=r['args']['seed'],coarse_checkpoints=coarse_rows,prepared_codec=str(prepared) if prepared else None,prepared_codec_sha256=file_hash(Path(prepared)/'codec.npz') if prepared else None,warning=WARNING)


def physical_context(coarse_raw,fine_size,norm):
    raw=upsample(coarse_raw,fine_size)
    mu=np.array(norm['mean'])[None,:,None,None];sd=np.array(norm['std'])[None,:,None,None]
    return ((raw-mu)/sd).astype('float32'),raw


def mean_stats(a):
    means=a.mean((-2,-1))
    return dict(plane_mean_mean=means.mean(0).tolist(),plane_mean_std=means.std(0).tolist(),mean_flow_energy=float(.5*np.mean(np.sum(means**2,axis=1))))


def evaluate(a,plan):
    seed(7200);out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True,exist_ok=True);write(out/'plan.json',plan)
    m,cm,norm,cn,arrays=load_pair(a.data,a.coarse);n=m['shape'][0];c=cm['shape'][0]
    reference_count=len(arrays['val'][0]) if a.reference_samples==0 else a.reference_samples
    if not 1<=a.fine_samples<=a.coarse_samples or reference_count<1:raise ValueError('Invalid sample counts')
    if reference_count>len(arrays['val'][0]):raise ValueError('Reference exceeds available planes')
    mu=np.array(norm['mean'])[None,:,None,None];sd=np.array(norm['std'])[None,:,None,None]
    cmu=np.array(cn['mean'])[None,:,None,None];csd=np.array(cn['std'])[None,:,None,None]
    coarse_ref=np.asarray(arrays['val'][1],dtype='float64')*csd+cmu
    ref_ids=np.linspace(0,len(arrays['val'][0])-1,reference_count,dtype=int).tolist()
    refspec=[];refres=[];refmeans=[];refalign=[]
    for i in ref_ids:
        x=np.asarray(arrays['val'][0][i:i+1],dtype='float64')*sd+mu
        ctx=low(torch.from_numpy(x),c).numpy();r=x-ctx
        refspec.append(spectrum(x));refres.append(spectrum(r));refmeans.append(x.mean((-2,-1))[0].tolist())
        refalign.append(energy_alignment(ctx[0],r[0],m['spacing'],min(16,c/6)))
    coarse_ref_spectrum=spectrum(coarse_ref)
    rck=torch.load(a.refiner,map_location=a.device,weights_only=False)
    refiner=FlowNet(**rck['config']).to(a.device);refiner.load_state_dict(rck['model']);refiner.eval()
    report=dict(plan=plan,args=vars(a),reference_indices=ref_ids,coarse_reference_features=features(coarse_ref),coarse_reference_spectrum=coarse_ref_spectrum.tolist(),coarse_reference_means=mean_stats(coarse_ref),fine_reference_spectrum=np.mean(refspec,0).tolist(),fine_reference_plane_means=refmeans,fine_reference_alignment=refalign,models=[],warning=WARNING)
    codec=None
    if plan.get('prepared_codec'):_,codec=load_preconditioned(a.coarse,plan['prepared_codec'])
    views=None
    for entry in plan['coarse_checkpoints']:
        ck=torch.load(entry['path'],map_location=a.device,weights_only=False)
        coarse_model=FlowNet(**ck['config']).to(a.device);coarse_model.load_state_dict(ck['model']);coarse_model.eval()
        coarse_fields=[];fine_spectra=[];residual_spectra=[];sample_rows=[];fine_means=[];carrier_spectra=[]
        for j in range(a.coarse_samples):
            s=getattr(a,'coarse_seed',7200)+j
            z=torch.randn((1,len(norm['mean']),c,c),device=a.device,generator=torch.Generator(device=a.device).manual_seed(s))
            if entry['kind']=='centered_fourier_preconditioned_flow':
                latent=generate_preconditioned(coarse_model,z,getattr(a,'coarse_steps',None) or a.steps,getattr(a,'coarse_method','euler')).cpu().numpy()
                rng=np.random.default_rng(s);mean=codec['training_plane_means'][int(rng.integers(len(codec['training_plane_means'])))][None]
                coarse_raw=decode_preconditioned(latent,codec['root'],mean)
            else:
                pred,_=sample(coarse_model,z,a.steps,c,False,s,1);coarse_raw=pred.cpu().numpy()*csd+cmu
            if not np.isfinite(coarse_raw).all():raise ValueError('Nonfinite coarse output')
            coarse_fields.append(coarse_raw[0])
            if j<a.fine_samples:
                normalized,carrier=physical_context(coarse_raw,n,norm);context=torch.tensor(normalized,device=a.device)
                noise=torch.randn(context.shape,device=a.device,generator=torch.Generator(device=a.device).manual_seed(getattr(a,'residual_seed',8200)+j))
                output=generate(refiner,context,noise,c,a.steps)
                if not torch.isfinite(output).all():raise ValueError('Nonfinite pipeline output')
                low_error=float(abs(low(output,c)-context).max().item())
                if low_error>1e-4:raise ValueError('Refinement changed coarse modes')
                raw=output.cpu().numpy()*sd+mu;residual=raw-carrier
                spec=spectrum(raw);fine_spectra.append(spec);residual_spectra.append(spectrum(residual));fine_means.append(raw.mean((-2,-1))[0].tolist())
                before=spectrum(coarse_raw);filtered=spectrum(carrier)
                common_limit=min(16,c//2-1)
                carrier_spectra.append(filtered)
                if not np.allclose(spec[1:common_limit+1],filtered[1:common_limit+1],atol=1e-6,rtol=1e-5):raise ValueError('Inherited common shells changed')
                row=dict(coarse_seed=s,residual_seed=getattr(a,'residual_seed',8200)+j,max_normalized_low_mode_error=low_error,physical_plane_mean_error=float(abs(raw.mean((-2,-1))-carrier.mean((-2,-1))).max()),coarse_removed_fluctuation_energy_fraction=float(max(0,1-filtered.sum()/max(before.sum(),1e-30))),alignment=energy_alignment(carrier[0],residual[0],m['spacing'],min(16,c/6)))
                sample_rows.append(row)
                if j==0:np.savez(out/f'example-{entry["kind"]}-{entry["seed"]}.npz',coarse_raw=coarse_raw,carrier=carrier,generated=raw,residual=residual)
                if views is None:
                    views=[coarse_ref[0,0],carrier[0,0],raw[0,0],residual[0,0]]
                    np.savez(out/'example.npz',coarse_raw=coarse_raw,carrier=carrier,generated=raw,residual=residual)
        coarse_fields=np.stack(coarse_fields);cs=spectrum(coarse_fields);fs=np.mean(fine_spectra,0);rf=np.mean(refspec,0)
        field_path=out/f'coarse-{entry["kind"]}-{entry["seed"]}.npy';np.save(field_path,coarse_fields.astype('float32'))
        result=dict(coarse_kind=entry['kind'],coarse_training_update=entry['training_update'],coarse_array_sha256=file_hash(field_path),coarse_training_seed=entry['seed'],coarse_samples=a.coarse_samples,fine_samples=a.fine_samples,coarse_spectrum=cs.tolist(),coarse_features=features(coarse_fields),coarse_means=mean_stats(coarse_fields),coarse_shell_ratio_1_16=(cs[1:17]/np.maximum(coarse_ref_spectrum[1:17],1e-30)).tolist(),fine_spectrum=fs.tolist(),matched_inherited_carrier_spectrum=np.mean(carrier_spectra,0).tolist(),fine_shell_ratio_1_16=(fs[1:17]/np.maximum(rf[1:17],1e-30)).tolist(),fine_spectrum_relative_l1=float(abs(fs-rf).sum()/rf.sum()),residual=stats(refres,residual_spectra,c),fine_plane_means=fine_means,samples=sample_rows)
        report['models'].append(result);write(out/'partial.json',report)
        print(f'Completed coarse seed {entry["seed"]}: {a.coarse_samples} coarse, {a.fine_samples} refined',flush=True)
    report['evaluation_source_hashes']={f:file_hash(f) for f in ['evaluate_pipeline.py','refinement.py','model.py','coarse_null.py','coupling.py','preconditioned_coarse.py']}
    write(out/'pipeline.json',report)
    lines=['# Saved-weight end-to-end pipeline','',WARNING,'','| Coarse kind / training seed | Fine shell1 / real | Fine shells1–4 / real | Residual / real | Residual spectrum L1 |','|---|---|---|---|---|']
    for r in report['models']:
        fs=np.array(r['fine_spectrum']);lines.append(f'| {r["coarse_kind"]} / {r["coarse_training_seed"]} | {r["fine_shell_ratio_1_16"][0]:.3f} | {fs[1:5].sum()/rf[1:5].sum():.3f} | {r["residual"]["residual_energy_ratio"]:.3f} | {r["residual"]["residual_spectrum_relative_l1"]:.3f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(16,4),layout='constrained')
    for j,(ax,v,title) in enumerate(zip(axes,views,['Unpaired real coarse u','Generated coarse context u','Refined generated u','Generated residual u'])):
        limit=max(abs(x).max() for x in views[:3]) if j<3 else abs(v).max()
        im=ax.imshow(v,cmap='RdBu_r',vmin=-limit,vmax=limit);ax.set_title(title);ax.axis('off');fig.colorbar(im,ax=ax,shrink=.7)
    fig.savefig(out/'pipeline.png',dpi=140);plt.close(fig)
    print((out/'summary.md').read_text(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['preflight','evaluate']);p.add_argument('--data',required=True);p.add_argument('--coarse',required=True);p.add_argument('--refiner',required=True);p.add_argument('--coarse-checkpoints',nargs='+',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');p.add_argument('--coarse-samples',type=int,default=32);p.add_argument('--fine-samples',type=int,default=8);p.add_argument('--reference-samples',type=int,default=0,help='0 means all validation planes; preferred canonical reference');p.add_argument('--steps',type=int,default=64);p.add_argument('--preconditioned');p.add_argument('--coarse-method',choices=['euler','heun'],default='euler');p.add_argument('--coarse-steps',type=int,help='Preconditioned coarse solver steps; refiner retains --steps');p.add_argument('--coarse-seed',type=int,default=7200);p.add_argument('--residual-seed',type=int,default=8200)
    a=p.parse_args()
    if min(a.coarse_samples,a.fine_samples,a.steps)<1 or a.reference_samples<0:p.error('Counts must be positive; reference=0 selects all validation')
    plan=preflight(a.data,a.coarse,a.refiner,a.coarse_checkpoints,a.preconditioned)
    if a.coarse_steps is not None and a.coarse_steps<1:p.error('Positive coarse step count required')
    if (a.coarse_method!='euler' or a.coarse_steps is not None) and any(r['kind']!='centered_fourier_preconditioned_flow' for r in plan['coarse_checkpoints']):p.error('Coarse solver overrides require preconditioned checkpoints only')
    if a.command=='preflight':
        load_pair(a.data,a.coarse);Path(a.out).parent.mkdir(parents=True,exist_ok=True);write(a.out,plan);print(json.dumps(plan,indent=2))
    else:evaluate(a,plan)


if __name__=='__main__':main()
