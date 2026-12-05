"""Vector, nonparaxial E/H angular spectrum with directional separation.

NumPy FFT basis is exp(+i Kx x + i Ky y); physical wave vectors are
qx=-Kx,qy=-Ky under COMSOL's exp(+i wt) convention.
"""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.constants import c, mu_0
from illumination import outgoing_kz


def check_array_memory(size,padding=1,kind='FFT'):
    """Reject impossible dense-grid allocations before constructing arrays."""
    import psutil
    count=(int(size)*int(padding))**2
    # Complex spectra, direction buffers, transforms, wavevectors and work arrays.
    estimated=count*(32 if kind=='FFT' else 16)*np.dtype(complex).itemsize
    available=psutil.virtual_memory().available
    if estimated>available*.7:
        raise MemoryError(f'{kind} grid requires about {estimated/1e9:.2f} GB of array working memory; '
                          f'available allocation budget is {available*.7/1e9:.2f} GB. Use bounded-memory Hankel or a smaller display grid.')
    return {'array_working_memory_estimate_bytes':estimated,'available_ram_bytes':available}


def reconstruct(data, x, y, taper_fraction=0.):
    X,Y=np.meshgrid(x,y,indexing='xy')
    radius,phi=np.hypot(X,Y),np.arctan2(Y,X)
    r=np.asarray(data['r_m'])
    inside=radius<=r[-1]
    rc=np.minimum(radius,r[-1])
    window=inside.astype(float)
    if taper_fraction:
        start=(1-taper_fraction)*r[-1]
        u=np.clip((radius-start)/(r[-1]-start),0,1)
        window*=0.5*(1+np.cos(np.pi*u))
    results=[]
    for name in ('E','H'):
        cyl=np.zeros((3,*radius.shape),complex)
        for mi,m in enumerate(data['modes']):
            values=CubicSpline(r,np.asarray(data[name])[mi],axis=-1,extrapolate=False)(rc)
            # Exact axis regularity of |m|=1 vector fields; no undefined phi.
            onaxis=radius==0
            if abs(m)==1:
                values[1,onaxis]=-1j*m*values[0,onaxis]
                values[2,onaxis]=0
            cyl+=values*np.exp(-1j*m*phi)[None,:,:]
        results.append(np.array([cyl[0]*np.cos(phi)-cyl[1]*np.sin(phi),
                                 cyl[0]*np.sin(phi)+cyl[1]*np.cos(phi),cyl[2]])*window)
    return tuple(results)


def poynting_z(E,H):
    return 0.5*np.real(E[0]*np.conj(H[1])-E[1]*np.conj(H[0]))


def modal_power(r,E,H):
    flux=np.real(np.sum(E[:,0]*np.conj(H[:,1])-E[:,1]*np.conj(H[:,0]),axis=0))
    return float(np.pi*np.trapezoid(r*flux,r)) if hasattr(np,'trapezoid') else float(np.pi*np.trapz(r*flux,r))


class VectorASM:
    def __init__(self,E,H,dx,wavelength,n=1.,padding=1):
        E,H=np.asarray(E),np.asarray(H)
        if E.shape!=H.shape or E.ndim!=3 or E.shape[0]!=3 or E.shape[1]!=E.shape[2]:
            raise ValueError('E/H must have shape (3,N,N)')
        if dx<=0 or wavelength<=0 or n<=0 or type(padding) is not int or padding<1:
            raise ValueError('Invalid spectral sampling')
        if not np.all(np.isfinite(E)) or not np.all(np.isfinite(H)):
            raise ValueError('Non-finite input fields')
        self.original_size=E.shape[-1]
        check_array_memory(self.original_size,padding)
        self.size=self.original_size*padding
        self.dx,self.wavelength,self.n=dx,wavelength,n
        self.offset=(self.size-self.original_size)//2
        self.crop=slice(self.offset,self.offset+self.original_size)
        pad0=self.offset; pad1=self.size-self.original_size-pad0
        def fft(field):
            padded=np.pad(field,((0,0),(pad0,pad1),(pad0,pad1)))
            return np.fft.fft2(np.fft.ifftshift(padded,axes=(-2,-1)),axes=(-2,-1))
        ef,hf=fft(E),fft(H)
        q=-2*np.pi*np.fft.fftfreq(self.size,d=dx)
        self.qx,self.qy=np.meshgrid(q,q,indexing='xy')
        self.k=2*np.pi*n/wavelength
        self.omega_mu=2*np.pi*c/wavelength*mu_0
        self.kz=outgoing_kz(self.k,np.hypot(self.qx,self.qy))
        grazing=np.abs(self.kz)<self.k*1e-8
        inv=np.zeros_like(self.kz); np.divide(1,self.kz,out=inv,where=~grazing)
        D=np.array([hf[1],-hf[0]])
        dot=self.qx*D[0]+self.qy*D[1]
        from_h=self.omega_mu*inv*np.array([D[0]-self.qx*dot/self.k**2,D[1]-self.qy*dot/self.k**2])
        self.forward=(ef[:2]+from_h)/2
        self.backward=(ef[:2]-from_h)/2
        self.forward[:,grazing]=0; self.backward[:,grazing]=0
        self.inv_kz=inv
        self.propagating=self.qx**2+self.qy**2<self.k**2
        denom=np.linalg.norm(ef)
        prop=self.propagating
        self.diagnostics={
            'backward_to_forward_propagating_E2':float(np.linalg.norm(self.backward[:,prop])**2/max(np.linalg.norm(self.forward[:,prop])**2,1e-300)),
            'discarded_grazing_E2_fraction':float(np.linalg.norm(ef[:,grazing])**2/max(denom**2,1e-300)),
            'input_longitudinal_consistency_relative':float(np.linalg.norm(ef[2]-(-self.qx*(self.forward[0]-self.backward[0])-self.qy*(self.forward[1]-self.backward[1]))*inv)/max(denom,1e-300))}

    def _full(self,transverse,sign):
        ex,ey=transverse
        ez=-sign*(self.qx*ex+self.qy*ey)*self.inv_kz
        qz=sign*self.kz
        E=np.array([ex,ey,ez])
        H=np.array([self.qy*ez-qz*ey,qz*ex-self.qx*ez,self.qx*ey-self.qy*ex])/self.omega_mu
        return E,H

    def propagate(self,dz,evanescent='decay',directions='forward',crop=True):
        if dz<0:
            raise ValueError('Negative dz would amplify outgoing evanescent noise; choose an upstream extraction plane')
        if evanescent not in ('decay','discard') or directions not in ('forward','both'):
            raise ValueError('Unknown spectrum propagation option')
        ef,hf=self._full(self.forward*np.exp(-1j*self.kz*dz),1)
        if evanescent=='discard':
            ef[:,~self.propagating]=0; hf[:,~self.propagating]=0
        if directions=='both':
            backward=self.backward.copy()
            # A source-free upper half-space cannot contain growing evanescent waves.
            backward[:,~self.propagating]=0
            eb,hb=self._full(backward*np.exp(1j*np.real(self.kz)*dz),-1)
            ef+=eb; hf+=hb
        def ifft(field):
            v=np.fft.fftshift(np.fft.ifft2(field,axes=(-2,-1)),axes=(-2,-1))
            return v[:,self.crop,self.crop] if crop else v
        return ifft(ef),ifft(hf)


def propagation_z_grid(cfg):
    """Requested absolute scan planes, without stepping beyond the upper bound."""
    p=cfg['propagation']
    start,stop,step=(p[k] for k in ('z_min_nm','z_max_nm','z_step_nm'))
    tolerance=32*np.finfo(float).eps*max(abs(start),abs(stop),step)
    z=np.arange(start,stop+step,step)
    return np.minimum(z[z<=stop+tolerance],stop)*1e-9


def propagate_run(out,cfg):
    if cfg['propagation'].get('method','fft')=='hankel':
        from vector_hankel import propagate_run as hankel_run
        return hankel_run(out,cfg)
    out=Path(out)
    with np.load(out/'near_field.npz',allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    p=cfg['propagation']; s=cfg['simulation']; N=p['grid_size']
    check_array_memory(N,p['zero_padding_factor'])
    axis=(np.arange(N)-N//2)*p['grid_step_nm']*1e-9
    E,H=reconstruct(data,axis,axis,p['edge_taper_fraction'])
    asm=VectorASM(E,H,p['grid_step_nm']*1e-9,cfg['illumination']['wavelength_nm']*1e-9,cfg['materials']['exit_n'],p['zero_padding_factor'])
    z=propagation_z_grid(cfg)
    xz,yz,longitudinal,axis_values,plane_peaks,power=[],[],[],[],[],[]
    for zi in z:
        ep,hp=asm.propagate(zi-s['extraction_z_nm']*1e-9,p['evanescent'],p['directions'])
        intensity=np.sum(abs(ep)**2,axis=0)
        xz.append(intensity[N//2,:]); yz.append(intensity[:,N//2])
        longitudinal.append(abs(ep[2,N//2,:])**2)
        axis_values.append(intensity[N//2,N//2]); plane_peaks.append(np.max(intensity))
        power.append(np.sum(poynting_z(ep,hp))*(p['grid_step_nm']*1e-9)**2)
    from analysis import find_focus
    focus=find_focus(z,np.array(axis_values),cfg['illumination']['amplitude_V_per_m']**2,p['focus_min_enhancement'],p['focus_min_prominence'],plane_peaks=plane_peaks,min_dominance=p['focus_axis_dominance'])
    selected=focus if focus is not None else int(np.argmax(axis_values))
    ef,hf=asm.propagate(z[selected]-s['extraction_z_nm']*1e-9,p['evanescent'],p['directions'])
    np.savez_compressed(out/'propagated.npz',x_m=axis,y_m=axis,z_m=z,xz_E2=xz,yz_E2=yz,
                        xz_Ez2=longitudinal,axis_E2=axis_values,plane_peaks=plane_peaks,power_W=power,
                        selected_index=selected,focus_index=-1 if focus is None else focus,E=ef,H=hf)
    radialE=np.asarray(data['E']); edge=abs(radialE[:,:,-1])
    diagnostics={**asm.diagnostics,'extraction_edge_to_peak_E2':float(np.sum(edge**2)/max(np.max(np.sum(abs(radialE)**2,axis=(0,1))),1e-300)),
                 'raw_radial_power_W':modal_power(data['r_m'],data['E'],data['H']),
                 'tapered_cartesian_power_W':float(np.sum(poynting_z(E,H))*(p['grid_step_nm']*1e-9)**2),
                 'fft_size_with_padding':asm.size,
                 'boundary_policy':'Measured field retained beyond SOL, cosine taper only at extraction edge; zero outside finite extraction disk',
                 'direction_policy':'forward outgoing half-space; both additionally retains backward propagating waves; growing evanescent waves excluded'}
    from configuration import write_json
    write_json(out/'propagation_config.json',cfg)
    write_json(out/'propagation_diagnostics.json',diagnostics)
    return diagnostics
