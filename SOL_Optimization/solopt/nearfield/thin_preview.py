"""Explicitly UNVALIDATED thin phase-screen preview, never a Maxwell surrogate.

Includes square clipping and periodic propagation, but omits relief coupling,
oblique interface response and edge scattering. Its errors MUST be measured
before using it for screening. This module cannot authorize optimization.
"""
import numpy as np
import psutil
from scipy.signal import czt
from ..geometry.coding import pattern_indices,cell_count
from ..comsol_backend.background import uniform_transmitted,Z0


def transmission_values(cfg):
    return tuple(complex(uniform_transmitted(0.,cfg,h)[0][0]) for h in (0.,cfg['si']['height_m']))


def strip_preview(task,polarization,harmonics=241):
    """Outgoing Maxwell-consistent modes of a thin-mask ASSUMPTION, not a solve."""
    from ..propagation.observables import DownwardOrders
    from ..coupling.grid_vie import require_lossless_physics
    from scipy.constants import c,mu_0
    cfg=task['config'];dr=cfg['si']['cell_width_m'];code=task['pattern'];s=cfg['comsol']
    require_lossless_physics(cfg['physics'])
    period=max(len(code),s['supercell_cells'])*dr+2*s['guard_nm']*1e-9
    q=2*np.pi*np.arange(-(harmonics//2),harmonics//2+1)/period
    t0,t1=transmission_values(cfg);amp=np.zeros(len(q),complex);amp[q==0]=t0
    for i,bit in enumerate(code):
        if bit=='1':
            center=(i+.5-len(code)/2)*dr
            amp+=(t1-t0)*dr/period*np.sinc(q*dr/(2*np.pi))*np.exp(1j*q*center)
    k=2*np.pi*cfg['physics']['substrate_n']/cfg['si']['wavelength_m'];keep=abs(q)<k
    q=q[keep];amp=amp[keep];b=np.sqrt(k*k-q*q)
    e=np.zeros((3,len(q)),complex);h=np.zeros_like(e);om=2*np.pi*c/cfg['si']['wavelength_m']*mu_0
    if polarization=='TE':e[1]=amp;h[0]=b*amp/om;h[2]=q*amp/om
    else:e[0]=amp;e[2]=q/b*amp;h[1]=-k*k/b*amp/om
    return DownwardOrders.from_components(q,np.zeros_like(q),e,h,period,cfg['si']['wavelength_m'],cfg['physics']['substrate_n'],0.)


def _zoom(spectrum,axis,period,source_start):
    """Same signed Fourier/cell-center CZT as the existing periodic propagator."""
    n=spectrum.shape[0];u=(axis-source_start)/period;step=u[1]-u[0] if len(u)>1 else 0.
    out=czt(np.fft.fftshift(spectrum),m=len(axis),w=np.exp(2j*np.pi*step),a=np.exp(-2j*np.pi*u[0]),axis=-1)
    out*=np.exp(2j*np.pi*(-(n//2))*u)[None,:]
    out=czt(out,m=len(axis),w=np.exp(2j*np.pi*step),a=np.exp(-2j*np.pi*u[0]),axis=-2)
    out*=np.exp(2j*np.pi*(-(n//2))*u)[:,None]
    return out


def square_preview(cfg,source_size,target_axis,research=False):
    if not research:raise ValueError('Explicit research=True required; thin structure model is unvalidated')
    p=cfg['physics'];n=int(source_size);period=cfg['si']['period_m'];w=cfg['si']['wavelength_m']
    if n<4 or n!=source_size or n>4096:raise ValueError('Source size must be an integer4..4096')
    if p['substrate_kappa']!=0 or p['ring_kappa']!=0:raise ValueError('Preview supports this lossless study only')
    code=cfg['geometry']['binary_pattern']
    if not code or len(code)!=cell_count(period,cfg['si']['cell_width_m']):raise ValueError('Explicit corner-reaching pattern required')
    if len(set(code))>1 and period/n>=w/(2*p['substrate_n']):raise ValueError('Propagating-wave Nyquist sampling required')
    estimated=160*n*n
    if estimated>2.9e9 or psutil.virtual_memory().available<estimated+1.5e9:raise MemoryError('Preview resource budget cannot preserve1.5GB')
    axis=(np.arange(n)+.5)*period/n-period/2
    bits=np.array(list(code),dtype=np.int8)
    t0,t1=transmission_values(cfg)
    mask=bits[pattern_indices(axis[None,:],axis[:,None],period,cfg['si']['cell_width_m'])]
    f=np.fft.fft2(t0+(t1-t0)*mask)/(n*n);del mask
    q=-2*np.pi*np.fft.fftfreq(n,d=period/n);k=2*np.pi*p['substrate_n']/w
    b2=k*k-q[:,None]**2-q[None,:]**2;keep=b2>k*k*1e-14
    beta=np.sqrt(np.maximum(b2,1.));del b2
    f*=keep*np.exp(-1j*beta*cfg['si']['focal_depth_m'])
    om=k*Z0/p['substrate_n'];target=np.asarray(target_axis,float)
    if target.ndim!=1 or len(target)<2 or not np.allclose(np.diff(target),np.diff(target)[0]):
        raise ValueError('Uniform target axis required')
    e=np.zeros((3,len(target),len(target)),complex);h=np.zeros_like(e)
    # Complete each outgoing spectral component sequentially to bound memory.
    e[0]=_zoom(f,target,period,axis[0])
    e[2]=_zoom(f*(q[None,:]/beta),target,period,axis[0])
    h[0]=_zoom(f*(q[:,None]*q[None,:]/beta/om),target,period,axis[0])
    h[1]=_zoom(f*(-beta-q[None,:]**2/beta)/om,target,period,axis[0])
    h[2]=_zoom(f*(-q[:,None]/om),target,period,axis[0])
    flux_modes=.5*abs(f)**2*(beta+q[None,:]**2/beta)/om
    pin=p['incident_n']*abs(p['amplitude_V_per_m'])**2*period**2/(2*Z0)
    transmission=float(flux_modes.sum()*period**2/pin)
    return e,h,{'structure_model':'UNVALIDATED thin binary phase screen; not COMSOL or self-consistent3D',
        'structure_model_validated':False,'production_authorized':False,'source_size':n,'source_step_m':period/n,
        'transmitted_propagating_power_over_Pin':transmission,'incident_power_W':pin,
        'side_flux':'paired periodic cancellation of assumed outgoing field',
        'absorption':'configured lossless materials; structure energy balance is not solved',
        'closed_box_balance':None,'reflection':None,'scope':'Research preview; cannot certify focus or candidate ranking'}
