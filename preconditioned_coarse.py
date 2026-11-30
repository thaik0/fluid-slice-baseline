"""Exploratory centered Fourier-preconditioned flow with a training empirical mean prior."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from coarse_null import fit,features
from data import digest
from model import FlowNet
from prepare_coarse import file_hash
from refinement import spectrum
from run import seed,sync,write

WARNING=('Exploratory representation/mean-prior bundle, not a single-factor attribution. Spectra and means are preconditioned from training data; compare higher-order features against the Gaussian null. Plane means are bootstrapped independently of learned fluctuations. Provisional validation split, no reserved test data.')


def project(x):
    n=x.shape[-1];k=torch.fft.fftfreq(n,device=x.device)*n;radius=torch.hypot(k[:,None],k[None,:]);mask=(radius>0)&(radius<n/2)
    return torch.fft.ifft2(torch.fft.fft2(x)*mask).real


def encode(raw,inverse):
    n=raw.shape[-1];f=np.fft.fft2(raw-raw.mean((-2,-1),keepdims=True))/n**2
    y=np.einsum('yxij,...jyx->...iyx',inverse,f)
    return np.fft.ifft2(y*n).real


def decode(latent,root,means):
    n=latent.shape[-1];f=np.fft.fft2(latent)/n**2
    return np.fft.ifft2(np.einsum('yxij,...jyx->...iyx',root,f)*n**3).real+means[...,None,None]


def prepare(data,out):
    data=Path(data);out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh preparation directory')
    m=json.loads((data/'manifest.json').read_text());norm=json.loads((data/'normalization.json').read_text());n=m['shape'][0]
    if digest(m)!=norm['manifest_sha256'] or m.get('data_kind')!='fourier_coarsened_prepared_planes' or n>128:raise ValueError('Expected bounded prepared coarse data')
    mu=np.array(norm['mean'])[None,:,None,None];sd=np.array(norm['std'])[None,:,None,None]
    train=np.load(data/'train.npy')*sd+mu
    means,root=fit(train);k=np.fft.fftfreq(n)*n;mask=(np.hypot(k[:,None],k[None,:])<n/2);mask[0,0]=False
    root*=mask[...,None,None];inverse=np.linalg.pinv(root,rcond=1e-8);out.mkdir(parents=True,exist_ok=True)
    np.savez(out/'codec.npz',root=root,inverse=inverse,training_plane_means=means)
    errors={}
    for split in ['train','val']:
        raw=np.load(data/f'{split}.npy')*sd+mu;y=encode(raw,inverse)
        recovered=decode(y,root,raw.mean((-2,-1)))
        filtered=np.fft.ifft2(np.fft.fft2(raw-raw.mean((-2,-1),keepdims=True))*mask).real+raw.mean((-2,-1),keepdims=True)
        errors[split]=float(abs(recovered-filtered).max())
        if errors[split]>1e-5:raise ValueError('Codec did not preserve retained physical fields')
        np.save(out/f'{split}.npy',y.astype('float32'))
    metadata=dict(latent_array_sha256={s:file_hash(out/f'{s}.npy') for s in ['train','val']},kind='centered_fourier_preconditioned_flow',manifest=m,normalization=norm,source_manifest_sha256=digest(m),source_array_sha256={s:file_hash(data/f'{s}.npy') for s in ['train','val']},codec_sha256=file_hash(out/'codec.npz'),roundtrip_max_error=errors,warning=WARNING)
    write(out/'metadata.json',metadata);print(json.dumps(dict(roundtrip_max_error=errors,shape=m['shape']),indent=2))


def load(data,prepared):
    data=Path(data);prepared=Path(prepared);meta=json.loads((prepared/'metadata.json').read_text())
    if json.loads((data/'manifest.json').read_text())!=meta['manifest'] or json.loads((data/'normalization.json').read_text())!=meta['normalization']:raise ValueError('Data metadata mismatch')
    if file_hash(prepared/'codec.npz')!=meta['codec_sha256']:raise ValueError('Codec changed')
    for s in ['train','val']:
        if file_hash(data/f'{s}.npy')!=meta['source_array_sha256'][s]:raise ValueError('Source arrays changed')
        if file_hash(prepared/f'{s}.npy')!=meta['latent_array_sha256'][s]:raise ValueError('Prepared arrays changed')
    return meta,np.load(prepared/'codec.npz')


@torch.no_grad()
def generate(model,noise,steps,method='euler'):
    if steps<1 or method not in ['euler','heun']:raise ValueError('Invalid solver')
    x=project(noise);dt=1/steps
    for i in range(steps):
        v=project(model(x,i*dt))
        if method=='euler':x=project(x+dt*v)
        else:
            trial=project(x+dt*v);v2=project(model(trial,(i+1)*dt))
            x=project(x+.5*dt*(v+v2))
    return x


def train(a,meta):
    seed(a.seed);out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh training directory')
    out.mkdir(parents=True,exist_ok=True);prepared=Path(a.prepared)
    tr=np.load(prepared/'train.npy',mmap_mode='r');val=torch.tensor(np.load(prepared/'val.npy')[:8],device=a.device)
    cfg=dict(channels=tr.shape[1],width=32,normalization='group',padding='circular');model=FlowNet(**cfg).to(a.device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    history=[];rng=np.random.default_rng(a.seed);vn=project(torch.randn(val.shape,device=a.device,generator=torch.Generator(device=a.device).manual_seed(9182)))
    sync(a.device);start=time.perf_counter()
    for step in range(1,a.updates+1):
        model.train();batch=[]
        for _ in range(8):
            x=np.array(tr[int(rng.integers(len(tr)))]);shift=rng.integers(x.shape[-1],size=2);batch.append(np.roll(x,shift,axis=(-2,-1)))
        target=torch.tensor(np.stack(batch),device=a.device);noise=project(torch.randn_like(target));t=torch.rand(8,1,1,1,device=a.device)
        loss=(project(model((1-t)*noise+t*target,t))-(target-noise)).square().mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step==1 or step%100==0 or step==a.updates:
            model.eval()
            with torch.no_grad():vl=(project(model((val+vn)/2,.5))-(val-vn)).square().mean().item()
            row=dict(step=step,train_loss=loss.item(),val_loss_t05=vl);history.append(row);print(row,flush=True)
            write(out/'partial.json',dict(args=vars(a),history=history))
        if step%1000==0 or step==a.updates:
            torch.save(dict(kind=meta['kind'],model=model.state_dict(),config=cfg,metadata=meta,args=vars(a),history=history,source_hash=file_hash(__file__)),out/f'checkpoint-{step}.pt')
    sync(a.device);write(out/'training.json',dict(args=vars(a),history=history,seconds=time.perf_counter()-start,config=cfg,source_hash=file_hash(__file__),parameters=sum(p.numel() for p in model.parameters()),warning=WARNING))


def evaluate(a,meta,codec):
    seed(7200);out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh evaluation directory')
    out.mkdir(parents=True,exist_ok=True);ck=torch.load(a.checkpoint,map_location=a.device,weights_only=False)
    if ck['metadata']!=meta:raise ValueError('Checkpoint/codec mismatch')
    model=FlowNet(**ck['config']).to(a.device);model.load_state_dict(ck['model']);model.eval();n=meta['manifest']['shape'][0]
    norm=meta['normalization'];reference=np.load(Path(a.data)/'val.npy')*np.array(norm['std'])[None,:,None,None]+np.array(norm['mean'])[None,:,None,None]
    rs=spectrum(reference);fields=[];gaussian=[]
    for j in range(a.samples):
        s=7200+j;z=torch.randn((1,3,n,n),device=a.device,generator=torch.Generator(device=a.device).manual_seed(s))
        y=generate(model,z,a.steps,getattr(a,'method','euler')).cpu().numpy();rng=np.random.default_rng(s);mean=codec['training_plane_means'][int(rng.integers(len(codec['training_plane_means'])))][None]
        raw=decode(y,codec['root'],mean);null=decode(project(z).cpu().numpy(),codec['root'],mean)
        if not np.isfinite(raw).all():raise ValueError('Nonfinite physical field')
        fields.append(raw[0]);gaussian.append(null[0])
    fields=np.stack(fields);gaussian=np.stack(gaussian);fs=spectrum(fields);gs=spectrum(gaussian)
    np.save(out/'generated.npy',fields.astype('float32'))
    report=dict(kind=meta['kind'],checkpoint_sha256=file_hash(a.checkpoint),codec_sha256=meta['codec_sha256'],source_manifest_sha256=meta['source_manifest_sha256'],training_seed=ck['args']['seed'],training_update=ck['history'][-1]['step'],args=vars(a),reference_features=features(reference),generated_features=features(fields),gaussian_features=features(gaussian),reference_spectrum=rs.tolist(),generated_spectrum=fs.tolist(),gaussian_spectrum=gs.tolist(),shell_ratio_1_16=(fs[1:17]/np.maximum(rs[1:17],1e-30)).tolist(),spectrum_relative_l1=float(abs(fs-rs).sum()/rs.sum()),gaussian_spectrum_relative_l1=float(abs(gs-rs).sum()/rs.sum()),generated_array_sha256=file_hash(out/'generated.npy'),source_hash=file_hash(__file__),warning=WARNING)
    write(out/'evaluation.json',report);print(json.dumps(dict(seed=report['training_seed'],update=report['training_update'],shell1_ratio=report['shell_ratio_1_16'][0],spectrum_l1=report['spectrum_relative_l1'],increment1_flatness=report['generated_features']['increments']['1'][1]['flatness']),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','train','evaluate']);p.add_argument('--data',required=True);p.add_argument('--prepared');p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=42);p.add_argument('--updates',type=int,default=5000);p.add_argument('--samples',type=int,default=32);p.add_argument('--steps',type=int,default=64);p.add_argument('--checkpoint');p.add_argument('--method',choices=['euler','heun'],default='euler',help='Heun uses two model evaluations per step')
    a=p.parse_args()
    if min(a.updates,a.samples,a.steps)<1:p.error('Positive counts required')
    if a.command=='prepare':prepare(a.data,a.out);return
    if not a.prepared:p.error('Prepared codec required')
    meta,codec=load(a.data,a.prepared)
    if a.command=='train':train(a,meta)
    else:
        if not a.checkpoint:p.error('Checkpoint required')
        evaluate(a,meta,codec)


if __name__=='__main__':main()
