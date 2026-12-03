"""Optional vector modal Hankel benchmark after the 2D FFT baseline.

Transforms Cartesian circular components with orders 1-m, -1-m and -m.
Directional splitting happens in the transverse spectral cylindrical basis;
longitudinal E and all H follow Maxwell, exactly as in vector_asm.
Direct quadrature avoids an angular/Cartesian grid, but is not an FFTLog
or a claim of arbitrary large-radius efficiency/convergence.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.special import jv
from scipy.constants import c,mu_0
from illumination import outgoing_kz


class HankelASM:
    def __init__(self,data,cfg):
        self.r=np.asarray(data['r_m']); self.modes=np.asarray(data['modes'])
        if self.r[0]!=0 or np.any(np.diff(self.r)<=0):
            raise ValueError('Hankel radial samples must increase from r=0')
        p=cfg['propagation']; wavelength=cfg['illumination']['wavelength_nm']*1e-9
        self.k=2*np.pi*cfg['materials']['exit_n']/wavelength
        self.omega_mu=2*np.pi*c/wavelength*mu_0
        self.qmax=min(np.pi/np.max(np.diff(self.r)),np.pi/(p['grid_step_nm']*1e-9))
        count=2*p['grid_size']*p['zero_padding_factor']+1
        self.q=np.linspace(0,self.qmax,count)
        self.kz=outgoing_kz(self.k,self.q)
        self.inv=np.zeros_like(self.kz); valid=abs(self.kz)>self.k*1e-8
        self.inv[valid]=1/self.kz[valid]
        self.propagating=self.q<self.k
        taper=np.ones_like(self.r)
        f=p['edge_taper_fraction']
        if f:
            u=np.clip((self.r/self.r[-1]-(1-f))/f,0,1)
            taper=.5*(1+np.cos(np.pi*u))
        orders=set(int(l) for m in self.modes for l in (1-m,-1-m,-m))
        kernels={l:jv(l,self.q[:,None]*self.r[None,:]) for l in orders}
        spectra=[]
        for mi,m in enumerate(self.modes):
            fields=[]
            for name in ('E','H'):
                fr,fp,fz=np.asarray(data[name])[mi]*taper
                coeff=[]
                for l,field in [(1-m,fr+1j*fp),(-1-m,fr-1j*fp),(-m,fz)]:
                    coeff.append(2*np.pi*(-1j)**int(l)*np.trapz(kernels[int(l)]*field[None,:]*self.r[None,:],self.r,axis=-1))
                plus,minus,long=coeff
                fields.append(np.array([(plus+minus)/2,(plus-minus)/(2j),long]))
            E,H=fields
            from_h=np.array([self.omega_mu*self.kz/self.k**2*H[1],-self.omega_mu*self.inv*H[0]])
            forward,backward=(E[:2]+from_h)/2,(E[:2]-from_h)/2
            # The kz=0 branch cannot be recovered from tangential E/H with
            # this splitting. Match the FFT baseline's explicit rejection.
            forward[:,~valid]=0; backward[:,~valid]=0
            spectra.append((forward,backward))
        self.spectra=spectra

    def propagate(self,dz,radial_out=None,evanescent='decay',directions='forward'):
        if dz<0: raise ValueError('Negative dz is not supported')
        if evanescent not in ('decay','discard') or directions not in ('forward','both'):
            raise ValueError('Unknown spectral option')
        ro=self.r if radial_out is None else np.asarray(radial_out)
        orders=set(int(l) for m in self.modes for l in (1-m,-1-m,-m))
        kernels={l:jv(l,ro[:,None]*self.q[None,:]) for l in orders}
        Eout,Hout=[],[]
        for m,(forward,backward) in zip(self.modes,self.spectra):
            fields=[]
            for sign,spectrum in [(1,forward),(-1,backward)]:
                if sign<0 and directions=='forward': continue
                phase=np.exp(-1j*self.kz*dz) if sign>0 else np.exp(1j*np.real(self.kz)*dz)
                er,ep=spectrum*phase
                if evanescent=='discard' or sign<0:
                    er=er.copy(); ep=ep.copy(); er[~self.propagating]=0; ep[~self.propagating]=0
                ez=sign*self.q*self.inv*er
                E=np.array([er,ep,ez])
                H=np.array([-sign*self.kz*ep,sign*self.kz*er+self.q*ez,-self.q*ep])/self.omega_mu
                fields.append((E,H))
            Em=sum(v[0] for v in fields); Hm=sum(v[1] for v in fields)
            result=[]
            for F in (Em,Hm):
                fr,fp,fz=F
                coeff=[]
                for l,spectrum in [(1-m,fr+1j*fp),(-1-m,fr-1j*fp),(-m,fz)]:
                    coeff.append(1j**int(l)/(2*np.pi)*np.trapz(kernels[int(l)]*spectrum[None,:]*self.q[None,:],self.q,axis=-1))
                plus,minus,long=coeff
                result.append(np.array([(plus+minus)/2,(plus-minus)/(2j),long]))
            Eout.append(result[0]); Hout.append(result[1])
        return np.asarray(Eout),np.asarray(Hout)


def propagate_modes(data,dz,cfg,radial_out=None):
    p=cfg['propagation']
    return HankelASM(data,cfg).propagate(dz,radial_out,p['evanescent'],p['directions'])


def benchmark_run(out,cfg):
    from vector_asm import reconstruct,VectorASM
    from configuration import write_json
    from validation import relative_error
    out=Path(out)
    with np.load(out/'near_field.npz') as f: data={k:f[k] for k in f.files}
    hankel=HankelASM(data,cfg); p=cfg['propagation']; N=p['grid_size']; dx=p['grid_step_nm']*1e-9
    axis=(np.arange(N)-N//2)*dx
    E,H=reconstruct(data,axis,axis,p['edge_taper_fraction'])
    fft=VectorASM(E,H,dx,cfg['illumination']['wavelength_nm']*1e-9,cfg['materials']['exit_n'],p['zero_padding_factor'])
    X,Y=np.meshgrid(axis,axis); mask=np.hypot(X,Y)<=p['observation_half_width_nm']*1e-9
    results=[]; fields=[]
    for z in np.asarray(cfg['validation']['observation_z_nm'])*1e-9:
        eh,hh=hankel.propagate(float(z-data['z_m']),evanescent=p['evanescent'],directions=p['directions'])
        hc=dict(r_m=data['r_m'],modes=data['modes'],E=eh,H=hh)
        ec,hcart=reconstruct(hc,axis,axis)
        ef,hf=fft.propagate(float(z-data['z_m']),p['evanescent'],p['directions'])
        results.append({'z_m':float(z),'complex_E_relative_to_FFT':relative_error(ec[:,mask],ef[:,mask])['relative'],
                        'complex_H_relative_to_FFT':relative_error(hcart[:,mask],hf[:,mask])['relative'],
                        'intensity_relative_to_FFT':relative_error(np.sum(abs(ec[:,mask])**2,axis=0),np.sum(abs(ef[:,mask])**2,axis=0))['relative']})
        fields.append((eh,hh))
    np.savez_compressed(out/'hankel_observations.npz',r_m=data['r_m'],modes=data['modes'],z_m=np.array(cfg['validation']['observation_z_nm'])*1e-9,E=np.array([f[0] for f in fields]),H=np.array([f[1] for f in fields]))
    report={'method':'Vector modal direct Hankel quadrature','source':str(out/'near_field.npz'),'spectral_samples':len(hankel.q),'max_transverse_wavenumber_per_m':hankel.qmax,
            'comparison_region_radius_m':p['observation_half_width_nm']*1e-9,'planes':results,
            'limitation':'Finite radial/spectral quadrature; performance and convergence for large SOLs require additional study. FFT remains baseline.'}
    write_json(out/'hankel_comparison.json',report)
    return report


if __name__=='__main__':
    from configuration import load_config
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    post=args.run_dir/'postprocess_config.json'
    cfg=load_config(post if post.exists() else args.run_dir/'config_snapshot.json')
    print(benchmark_run(args.run_dir,cfg))
