"""Frozen-model assessment on unused windows and matched coarse sampler diagnostics."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from audit_reference import canonical
from coarse_null import features
from collect_preconditioned import flatness_error
from confirm_refinement import stats
from coupling import energy_alignment
from data import digest
from model import FlowNet
from preconditioned_coarse import project,decode,load as load_codec
from prepare_coarse import file_hash
from refinement import low,high,generate,spectrum
from run import seed,sync,write

WARNING=('Frozen-model assessment, not independently validated test performance. Original reserved test untouched; normalization and priors are not refitted. New windows may expose nonstationarity. Sampler/seed42 diagnostics are exploratory; primary candidates remain the frozen1000-update weights.')


def load_windows(root,source_manifest_sha):
    root=Path(root);plan=json.loads((root/'assessment-plan.json').read_text());prep=json.loads((root/'preparation.json').read_text())
    if plan.get('kind')!='unused_temporal_assessment' or prep['fine_shape']!=plan['source_shape']:raise ValueError('Invalid assessment geometry/schema')
    if digest(plan)!=prep['plan_sha256'] or plan['source_manifest_sha256']!=source_manifest_sha:raise ValueError('Assessment provenance mismatch')
    result=[]
    for w,r in zip(plan['windows'],prep['windows']):
        if not w['label'].replace('-','').replace('_','').isalnum():raise ValueError('Unsafe assessment label')
        if w['label']!=r['label']:raise ValueError('Window ordering mismatch')
        folder=root/w['label'];fine=folder/'fine-physical.npy';coarse=folder/'coarse-physical.npy'
        if file_hash(fine)!=r['fine_array_sha256'] or file_hash(coarse)!=r['coarse_array_sha256']:raise ValueError('Assessment arrays changed')
        x=np.load(fine,mmap_mode='r');c=np.load(coarse,mmap_mode='r')
        if x.shape!=(w['planes'],len(plan['channels']),*prep['fine_shape']) or c.shape!=(w['planes'],len(plan['channels']),*prep['coarse_shape']):raise ValueError('Assessment shape/count mismatch')
        result.append((w,x,c))
    if len(result)!=len(plan['windows']) or len(prep['windows'])!=len(result):raise ValueError('Incomplete assessment preparation')
    return plan,result


@torch.no_grad()
def sample_latent(model,noise,steps,method):
    if steps<1 or method not in ['euler','heun']:raise ValueError('Invalid solver')
    x=project(noise);dt=1/steps
    for i in range(steps):
        v=project(model(x,i*dt))
        if method=='euler':x=project(x+dt*v)
        else:
            trial=project(x+dt*v);v2=project(model(trial,(i+1)*dt));x=project(x+.5*dt*(v+v2))
    return x


def prior_gain(raw,prior):
    n=raw.shape[-1];k=np.fft.fftfreq(n)*n;mask=np.rint(np.hypot(k[:,None],k[None,:]))==1
    x=np.fft.fft2(raw)[...,mask];z=np.fft.fft2(prior)[...,mask];den=float(np.sum(abs(z)**2));gain=float(np.real(x*z.conj()).sum()/max(den,1e-30))
    return dict(first_shell_real_linear_gain_from_prior=gain,first_shell_energy_explained_by_gain=float(gain*gain*den/max(float(np.sum(abs(x)**2)),1e-30)))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--assessment',required=True);ap.add_argument('--frozen-plan',required=True);ap.add_argument('--baseline-report',required=True);ap.add_argument('--coarse-data',required=True);ap.add_argument('--seed42-final',required=True);ap.add_argument('--seed42-final-sha',required=True);ap.add_argument('--out',required=True);ap.add_argument('--device',default='cpu');ap.add_argument('--samples',type=int,default=32)
    a=ap.parse_args();seed(16200);out=Path(a.out)
    if a.samples<1:ap.error('Positive sample count required')
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh assessment output directory')
    frozen=json.loads(Path(a.frozen_plan).read_text());base=json.loads(Path(a.baseline_report).read_text())
    if base['plan']!=frozen:raise ValueError('Baseline/frozen plan mismatch')
    if file_hash(frozen['refiner_checkpoint'])!=frozen['refiner_sha256'] or file_hash(Path(frozen['prepared_codec'])/'codec.npz')!=frozen['prepared_codec_sha256']:raise ValueError('Frozen refiner/codec changed')
    for row in frozen['coarse_checkpoints']:
        if file_hash(row['path'])!=row['sha256']:raise ValueError('Frozen coarse checkpoint changed')
    if file_hash(a.seed42_final)!=a.seed42_final_sha:raise ValueError('Diagnostic checkpoint changed')
    plan,windows=load_windows(a.assessment,frozen['fine_manifest_sha256']);meta,codec=load_codec(a.coarse_data,frozen['prepared_codec']);n=meta['manifest']['shape'][0]
    if meta['source_manifest_sha256']!=frozen['coarse_manifest_sha256']:raise ValueError('Codec/source mismatch')
    out.mkdir(parents=True,exist_ok=True);write(out/'frozen-plan.json',frozen)
    report=dict(args=vars(a),assessment_plan=plan,assessment_preparation_sha256=file_hash(Path(a.assessment)/'preparation.json'),baseline_pipeline_sha256=file_hash(a.baseline_report),reference_windows=[],coarse_sampler_cases=[],conditional_windows=[],warning=WARNING)
    for window,fine,coarse in windows:
        full=canonical(fine,n);cf=features(coarse);sp=spectrum(coarse)
        groups=[];zcount=len(plan['slice_indices'])
        for i,r in enumerate(window['snapshots']):
            fields=coarse[i*zcount:(i+1)*zcount];groups.append(dict(time=r['time'],spectrum=spectrum(fields).tolist(),features=features(fields)))
        report['reference_windows'].append(dict(label=window['label'],requested_window=window['requested_window'],planes=len(fine),coarse_features=cf,coarse_spectrum=sp.tolist(),fine_reference=full,snapshot_groups=groups,shell1_relative_to_original_val=float(sp[1]/base['coarse_reference_spectrum'][1])))
        write(out/'partial.json',report)
    report['reused_unconditional_pipeline']=[]
    for reference in report['reference_windows']:
        rs=np.array(reference['fine_reference']['full_spectrum']);rr=np.array(reference['fine_reference']['residual_spectrum'])
        for m in base['models']:
            fs=np.array(m['fine_spectrum']);fg=np.array(m['residual']['generated_residual_spectrum'])
            report['reused_unconditional_pipeline'].append(dict(window=reference['label'],kind=m['coarse_kind'],training_seed=m['coarse_training_seed'],source='previous frozen fresh-noise pipeline,not new draws',samples=m['fine_samples'],shell1_ratio=float(fs[1]/rs[1]),full_spectrum_l1=float(abs(fs-rs).sum()/rs.sum()),residual_energy_ratio=float(fg.sum()/max(rr.sum(),1e-30)),residual_spectrum_l1=float(abs(fg-rr).sum()/max(rr.sum(),1e-30))))
    cases=[dict(r,primary=True) for r in frozen['coarse_checkpoints'] if r['kind']=='centered_fourier_preconditioned_flow']
    if [r['seed'] for r in cases]!=[42,43,44]:raise ValueError('Expected frozen primary seeds42–44')
    diagnostic=dict(cases[0],path=a.seed42_final,sha256=a.seed42_final_sha,seed=42,training_update=5000,primary=False);cases.append(diagnostic)
    noise=torch.stack([torch.randn((3,n,n),device=a.device,generator=torch.Generator(device=a.device).manual_seed(16200+i)) for i in range(a.samples)])
    means=np.stack([codec['training_plane_means'][int(np.random.default_rng(16200+i).integers(len(codec['training_plane_means'])))] for i in range(a.samples)])
    prior=decode(project(noise).cpu().numpy(),codec['root'],means);prior_features=features(prior);prior_spec=spectrum(prior)
    np.save(out/'matched-gaussian.npy',prior.astype('float32'))
    report['matched_gaussian_prior']=dict(features=prior_features,spectrum=prior_spec.tolist(),array_sha256=file_hash(out/'matched-gaussian.npy'))
    methods=[('euler',64),('euler',128),('euler',256),('heun',32),('heun',64)]
    for case in cases:
        ck=torch.load(case['path'],map_location=a.device,weights_only=False)
        if ck['metadata']!=meta or ck['args']['seed']!=case['seed'] or ck['history'][-1]['step']!=case['training_update']:raise ValueError('Case metadata/update mismatch')
        model=FlowNet(**ck['config']).to(a.device);model.load_state_dict(ck['model']);model.eval()
        for method,steps in methods:
            sync(a.device);start=time.perf_counter();latent=sample_latent(model,noise,steps,method);sync(a.device);sampling_seconds=time.perf_counter()-start
            raw=decode(latent.cpu().numpy(),codec['root'],means)
            if not np.isfinite(raw).all():raise ValueError('Nonfinite generated field')
            fs=spectrum(raw);ff=features(raw);targets=[dict(label='original-val',spectrum=base['coarse_reference_spectrum'],features=base['coarse_reference_features'])]+[dict(label=r['label'],spectrum=r['coarse_spectrum'],features=r['coarse_features']) for r in report['reference_windows']]
            metrics=[]
            for target in targets:
                rs=np.array(target['spectrum']);metrics.append(dict(reference=target['label'],shell1_ratio=float(fs[1]/rs[1]),spectrum_l1=float(abs(fs-rs).sum()/rs.sum()),flatness_error=flatness_error(ff,target['features']),gaussian_flatness_error=flatness_error(prior_features,target['features'])))
            field_path=out/f'coarse-seed{case["seed"]}-update{case["training_update"]}-{method}{steps}.npy';np.save(field_path,raw.astype('float32'))
            row=dict(generated_array_sha256=file_hash(field_path),training_seed=case['seed'],training_update=case['training_update'],primary=case['primary'],checkpoint_sha256=case['sha256'],method=method,steps=steps,nfe=steps*(2 if method=='heun' else 1),sampling_seconds=sampling_seconds,case_seconds=time.perf_counter()-start,noise_seed_base=16200,samples=a.samples,batch=a.samples,spectrum=fs.tolist(),features=ff,prior_gain=prior_gain(raw,prior),metrics=metrics)
            report['coarse_sampler_cases'].append(row);write(out/'partial.json',report);print(f'Assessed seed{case["seed"]} update{case["training_update"]} {method}{steps}',flush=True)
    rck=torch.load(frozen['refiner_checkpoint'],map_location=a.device,weights_only=False);refiner=FlowNet(**rck['config']).to(a.device);refiner.load_state_dict(rck['model']);refiner.eval();norm=rck['normalization'];mu=np.array(norm['mean'])[None,:,None,None];sd=np.array(norm['std'])[None,:,None,None]
    index=0
    for window,fine,coarse in windows:
        zcount=len(plan['slice_indices']);snapshot_ids=np.linspace(0,len(window['snapshots'])-1,min(4,len(window['snapshots'])),dtype=int);ids=[int(s*zcount+z) for s in snapshot_ids for z in range(zcount)];rows=[];refs=[];gens=[];generated_fields=[]
        for i in ids:
            physical=np.asarray(fine[i:i+1],dtype='float64');x=torch.tensor(((physical-mu)/sd).astype('float32'),device=a.device);context=low(x,n);target=high(x,n)
            s=14200+index;index+=1;z=torch.randn(x.shape,device=a.device,generator=torch.Generator(device=a.device).manual_seed(s));pred=generate(refiner,context,z,n,64)
            if not torch.isfinite(pred).all():raise ValueError('Nonfinite conditional output')
            error=float(abs(low(pred,n)-context).max().item())
            if error>1e-4:raise ValueError('Supplied future coarse modes changed')
            raw_context=context.cpu().numpy()*sd+mu;real_res=target.cpu().numpy()*sd;gen_res=(pred-context).cpu().numpy()*sd
            generated_fields.append((pred.cpu().numpy()*sd+mu)[0].astype('float32'))
            refs.append(spectrum(real_res));gens.append(spectrum(gen_res));rows.append(dict(assessment_plane_index=i,noise_seed=s,time=window['snapshots'][i//zcount]['time'],z=plan['slice_indices'][i%zcount],max_normalized_low_error=error,real_alignment=energy_alignment(raw_context[0],real_res[0],plan['source_spacing'],min(16,n/6)),generated_alignment=energy_alignment(raw_context[0],gen_res[0],plan['source_spacing'],min(16,n/6))))
        field_path=out/f'{window["label"]}-conditional-generated.npy';np.save(field_path,np.stack(generated_fields))
        report['conditional_windows'].append(dict(warning='Real future coarse contexts are supplied; residual comparisons use exactly the selected contexts,not the full64 reference or end-to-end generated contexts.',generated_array_sha256=file_hash(field_path),label=window['label'],matched_selected_contexts=ids,samples=rows,residual=stats(refs,gens,n)));write(out/'partial.json',report)
    report['source_hash']=file_hash(__file__);write(out/'assessment.json',report)
    print('Frozen assessment complete',flush=True)


if __name__=='__main__':main()
