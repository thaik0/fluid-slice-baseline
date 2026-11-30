"""Descriptive planar coarse-gradient/residual-energy alignment; not full 3D strain."""
import numpy as np


def energy_alignment(context,residual,spacing,cutoff=16):
    context=np.asarray(context,dtype='float64');residual=np.asarray(residual,dtype='float64')
    if context.shape!=residual.shape or context.ndim!=3 or context.shape[-1]!=context.shape[-2] or spacing<=0 or cutoff<=0:
        raise ValueError('Expected matching CHW square fields and positive spacing/cutoff')
    if not np.isfinite(context).all() or not np.isfinite(residual).all():raise ValueError('Nonfinite field')
    n=context.shape[-1];k=np.fft.fftfreq(n,d=spacing)*2*np.pi;f=np.fft.fft2(context)
    dy=np.fft.ifft2(f*(1j*k[:,None])).real;dx=np.fft.ifft2(f*(1j*k[None,:])).real
    grad=(dx**2+dy**2).sum(0);energy=.5*(residual**2).sum(0)
    q=np.fft.fftfreq(n)*n;mask=np.hypot(q[:,None],q[None,:])<cutoff
    def smooth(a):return np.fft.ifft2(np.fft.fft2(a)*mask).real
    a=smooth(grad);b=smooth(energy);a-=a.mean();b-=b.mean()
    denom=np.sqrt(np.mean(a*a)*np.mean(b*b))
    corr=float(np.clip(np.mean(a*b)/denom,-1,1)) if denom>1e-25 else None
    return dict(gradient_energy_envelope_correlation=corr,gradient_energy_mean=float(grad.mean()),residual_energy_mean=float(energy.mean()),envelope_integer_radius_strictly_less_than=cutoff,warning='Descriptive correlation of smoothed energy maps, not a conditional likelihood or full 3D strain statistic.')
