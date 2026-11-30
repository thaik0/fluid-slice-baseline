"""Matched three-arm screen of an analytic Gaussian velocity plus learned residual."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from model import FlowNet
from preconditioned_coarse import load,project,decode,generate
from prepare_coarse import file_hash
from coarse_null import features
from collect_preconditioned import flatness_error
from phase_surrogate import scramble,per_plane
from refinement import spectrum
from run import seed,sync,write

ARMS={'standard':(False,False),'zero-head':(False,True),'bridge-zero-head':(True,True)}
WARNING='Original-validation exploratory screen only. Three training seeds and matched draws; no independent test or causal explanation of previous failures. Gaussian bridge adds an analytic prior, not evidence of learned spectral fidelity. No training prior, mean prior or normalization is refitted.'


def gaussian_velocity(x,t):
    # Independent equal-covariance Gaussian endpoints: Cov(X1-X0,Xt)/Var(Xt).
    t=torch.as_tensor(t,device=x.device,dtype=x.dtype).reshape(-1,1,1,1)
    return ((2*t-1)/((1-t).square()+t.square()))*x


class BridgeFlow(FlowNet):
    def __init__(self,gaussian_bridge=False,**config):
        super().__init__(**config);self.gaussian_bridge=gaussian_bridge

    def forward(self,x,t):
        y=super().forward(x,t)
        return y+gaussian_velocity(x,t) if self.gaussian_bridge else y


def make_model(config,arm,device):
    bridge,zero=ARMS[arm];model=BridgeFlow(**config,gaussian_bridge=bridge).to(device)
    if zero:
        torch.nn.init.zeros_(model.out.weight);torch.nn.init.zeros_(model.out.bias)
    return model


def train_arm(a,meta,arm,s,out):
    seed(s);out.mkdir(parents=True);data=np.load(Path(a.prepared)/'train.npy',mmap_mode='r');val=torch.tensor(np.load(Path(a.prepared)/'val.npy')[:8],device=a.device)
    cfg=dict(channels=data.shape[1],width=a.width,normalization='group',padding='circular');model=make_model(cfg,arm,a.device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    rng=np.random.default_rng(s);schedule=hashlib.sha256();history=[];vn=project(torch.randn(val.shape,device=a.device,generator=torch.Generator(device=a.device).manual_seed(9182)))
    sync(a.device);start=time.perf_counter()
    for step in range(1,a.updates+1):
        model.train();batch=[]
        for _ in range(8):
            i=int(rng.integers(len(data)));shift=rng.integers(data.shape[-1],size=2)
            schedule.update(np.asarray([i,*shift],dtype='<i8').tobytes());batch.append(np.roll(np.array(data[i]),shift,axis=(-2,-1)))
        target=torch.tensor(np.stack(batch),device=a.device);noise=project(torch.randn_like(target));t=torch.rand(8,1,1,1,device=a.device)
        loss=(project(model((1-t)*noise+t*target,t))-(target-noise)).square().mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step==1 or step%100==0 or step==a.updates:
            model.eval()
            with torch.no_grad():vl=float((project(model((val+vn)/2,.5))-(val-vn)).square().mean())
            history.append(dict(step=step,train_loss=float(loss.detach()),val_loss_t05=vl))
    sync(a.device);seconds=time.perf_counter()-start
    state=torch.cuda.get_rng_state(a.device) if str(a.device).startswith('cuda') else torch.get_rng_state()
    provenance=dict(training_schedule_sha256=schedule.hexdigest(),final_torch_rng_sha256=hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest())
    config=dict(cfg,gaussian_bridge=ARMS[arm][0]);path=out/'checkpoint.pt'
    torch.save(dict(kind='analytic_gaussian_bridge_screen',arm=arm,seed=s,updates=a.updates,config=config,model=model.state_dict(),metadata=meta,history=history,provenance=provenance),path)
    write(out/'training.json',dict(arm=arm,seed=s,updates=a.updates,seconds=seconds,config=config,history=history,provenance=provenance,checkpoint_sha256=file_hash(path)))
    return model,dict(arm=arm,training_seed=s,updates=a.updates,training_seconds=seconds,checkpoint_sha256=file_hash(path),**provenance)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');p.add_argument('--updates',type=int,default=1000);p.add_argument('--samples',type=int,default=32);p.add_argument('--width',type=int,default=32);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);a=p.parse_args()
    if not 1<=a.updates<=1000 or not 1<=a.samples<=32 or len(a.seeds)!=len(set(a.seeds)):p.error('Bounded screen requires <=1000 updates, <=32 draws, distinct seeds')
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh output root')
    meta,codec=load(a.data,a.prepared);out.mkdir(parents=True,exist_ok=True);n=meta['manifest']['shape'][0];norm=meta['normalization']
    reference=np.load(Path(a.data)/'val.npy')*np.array(norm['std'])[None,:,None,None]+np.array(norm['mean'])[None,:,None,None];rs=spectrum(reference);rf=features(reference)
    noise=torch.stack([torch.randn((3,n,n),device=a.device,generator=torch.Generator(device=a.device).manual_seed(20200+i)) for i in range(a.samples)])
    means=np.stack([codec['training_plane_means'][int(np.random.default_rng(20200+i).integers(len(codec['training_plane_means'])))] for i in range(a.samples)])
    prior=decode(project(noise).cpu().numpy(),codec['root'],means);pf=features(prior)
    report=dict(args=vars(a),codec_sha256=meta['codec_sha256'],manifest_sha256=meta['source_manifest_sha256'],reference_spectrum=rs.tolist(),reference_features=rf,gaussian_spectrum=spectrum(prior).tolist(),gaussian_flatness_error=flatness_error(pf,rf),rows=[],warning=WARNING)
    write(out/'plan.json',dict(arms=ARMS,args=vars(a),codec_sha256=meta['codec_sha256'],source_sha256=file_hash(__file__),generation_seed_base=20200,phase_seed_base=21200,method='heun',steps=32,selection='all three seeds and all three fixed arms reported; original validation only; no automatic replacement of prototype',warning=WARNING))
    schedules={}
    for s in a.seeds:
        for arm in ARMS:
            folder=out/f'seed-{s}'/arm;model,row=train_arm(a,meta,arm,s,folder/'train');model.eval()
            key=(row['training_schedule_sha256'],row['final_torch_rng_sha256'])
            if s in schedules and schedules[s]!=key:raise ValueError('Training draws differ across paired arms')
            schedules[s]=key
            with torch.no_grad():latent=generate(model,noise,32,'heun').cpu().numpy()
            raw=decode(latent,codec['root'],means)
            if not np.isfinite(raw).all():raise ValueError('Nonfinite generation')
            np.save(folder/'generated.npy',raw.astype('float32'));ff=features(raw);fs=spectrum(raw);phase=np.stack([scramble(x,21200+i) for i,x in enumerate(raw)])
            row.update(method='heun',steps=32,nfe=64,generated_array_sha256=file_hash(folder/'generated.npy'),spectrum=fs.tolist(),shell1_ratio=float(fs[1]/rs[1]),spectrum_l1=float(abs(fs-rs).sum()/rs.sum()),flatness_error=flatness_error(ff,rf),features=ff,per_plane_flatness=per_plane(raw),phase_per_plane_flatness=per_plane(phase))
            report['rows'].append(row);write(out/'partial.json',report);print(json.dumps({k:row[k] for k in ['arm','training_seed','training_seconds','shell1_ratio','spectrum_l1','flatness_error']}),flush=True)
    write(out/'screen.json',report)


if __name__=='__main__':main()
