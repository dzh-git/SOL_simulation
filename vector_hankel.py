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
from scipy.special import jv,j0,j1
from scipy.constants import c,mu_0
from illumination import outgoing_kz


def trapezoid_weights(x):
    x=np.asarray(x); weights=np.empty_like(x,dtype=float)
    weights[0]=(x[1]-x[0])/2; weights[-1]=(x[-1]-x[-2])/2
    weights[1:-1]=(x[2:]-x[:-2])/2
    return weights


def bessel_kernels(argument):
    """Orders 0/1/2 with stable origin and fast real-argument functions."""
    k0=j0(argument); k1=j1(argument)
    k2=np.zeros_like(argument)
    np.divide(2*k1,argument,out=k2,where=argument!=0); k2-=k0
    small=abs(argument)<1e-3
    k2[small]=jv(2,argument[small])
    return {0:k0,1:k1,2:k2}


def order_sign(order):
    return -1 if order<0 and abs(order)%2 else 1


class HankelASM:
    def __init__(self,data,cfg,chunk_size=None):
        self.r=np.asarray(data['r_m']); self.modes=np.asarray(data['modes'])
        if self.r[0]!=0 or np.any(np.diff(self.r)<=0):
            raise ValueError('Hankel radial samples must increase from r=0')
        p=cfg['propagation']; wavelength=cfg['illumination']['wavelength_nm']*1e-9
        self.k=2*np.pi*cfg['materials']['exit_n']/wavelength
        self.omega_mu=2*np.pi*c/wavelength*mu_0
        nyquist=np.pi/np.max(np.diff(self.r))
        ratio=p.get('hankel_qmax_over_k',0.)
        self.qmax=min(nyquist,self.k*ratio if ratio>0 else np.pi/(p['grid_step_nm']*1e-9))
        oversampling=p.get('hankel_spectral_oversampling',4.)
        required=int(np.ceil(self.qmax*self.r[-1]/np.pi*oversampling))+1
        count=p.get('hankel_spectral_samples',0)
        if not count:
            count=max(2*p['grid_size']*p['zero_padding_factor']+1,required)
            if count%2==0: count+=1
        elif count<required:
            raise ValueError(f'Hankel spectral grid undersamples aperture: need >= {required} points')
        self.chunk_size=chunk_size or p.get('hankel_chunk_size',256)
        self.cache_bytes=p.get('hankel_inverse_cache_mb',512.)*1024**2
        self.inverse_cache=None
        base_count=count
        base_q=np.linspace(0,self.qmax,count)
        origin_z=float(data['z_m']) if 'z_m' in data else cfg['simulation']['extraction_z_nm']*1e-9
        phase_zmax=max([p['z_max_nm']]+cfg.get('validation',{}).get('observation_z_nm',[]))
        self.max_phase_distance=max(0.,phase_zmax*1e-9-origin_z)
        phase_over=p.get('hankel_phase_oversampling',4.)
        # Uniform kz samples resolve exp(-i kz dz) even at grazing, while
        # retaining uniform q samples for the finite radial source transform.
        phase_count=max(2,int(np.ceil(self.k*self.max_phase_distance*phase_over/np.pi))+1)
        longitudinal=np.linspace(0,self.k,phase_count)
        phase_q=np.sqrt(np.maximum(0,self.k**2-longitudinal**2))
        extra=[]
        if self.qmax>self.k and self.max_phase_distance>0:
            alpha_max=np.sqrt(self.qmax**2-self.k**2)
            alpha_min=min(alpha_max,1/(16*phase_over*self.max_phase_distance))
            alpha_count=max(2,int(np.ceil(4*phase_over*np.log(alpha_max/alpha_min)))+1)
            alpha=np.geomspace(alpha_min,alpha_max,alpha_count)
            extra=np.sqrt(self.k**2+alpha**2)
        self.q=np.unique(np.concatenate([base_q,phase_q[phase_q<=self.qmax],np.asarray(extra)]))
        count=len(self.q)
        self.kz=outgoing_kz(self.k,self.q)
        self.inv=np.zeros_like(self.kz); valid=abs(self.kz)>self.k*1e-8
        self.inv[valid]=1/self.kz[valid]
        self.propagating=self.q<self.k
        taper=np.ones_like(self.r)
        f=p['edge_taper_fraction']
        if f:
            u=np.clip((self.r/self.r[-1]-(1-f))/f,0,1)
            taper=.5*(1+np.cos(np.pi*u))
        wr=trapezoid_weights(self.r)*self.r
        self.wq=trapezoid_weights(self.q)*self.q
        channels={order:[] for order in (0,1,2)}
        for mi,m in enumerate(self.modes):
            for fi,name in enumerate(('E','H')):
                fr,fp,fz=np.asarray(data[name])[mi]*taper
                for ci,(order,field) in enumerate([(1-m,fr+1j*fp),(-1-m,fr-1j*fp),(-m,fz)]):
                    channels[abs(int(order))].append((mi,fi,ci,int(order),field))
        inputs={order:np.column_stack([v[4]*wr for v in group]) for order,group in channels.items()}
        transformed=np.zeros((len(self.modes),2,3,count),complex)
        max_rows=0
        for start in range(0,count,self.chunk_size):
            stop=min(count,start+self.chunk_size); max_rows=max(max_rows,stop-start)
            kernels=bessel_kernels(self.q[start:stop,None]*self.r[None,:])
            for order,group in channels.items():
                values=kernels[order]@inputs[order]
                for ci,(mi,fi,component,actual_order,_) in enumerate(group):
                    transformed[mi,fi,component,start:stop]=2*np.pi*(-1j)**actual_order*order_sign(actual_order)*values[:,ci]
            del kernels
        spectra=[]
        for mi,m in enumerate(self.modes):
            fields=[]
            for fi in (0,1):
                plus,minus,long=transformed[mi,fi]
                fields.append(np.array([(plus+minus)/2,(plus-minus)/(2j),long]))
            E,H=fields
            from_h=np.array([self.omega_mu*self.kz/self.k**2*H[1],-self.omega_mu*self.inv*H[0]])
            forward,backward=(E[:2]+from_h)/2,(E[:2]-from_h)/2
            # The kz=0 branch cannot be recovered from tangential E/H with
            # this splitting. Match the FFT baseline's explicit rejection.
            forward[:,~valid]=0; backward[:,~valid]=0
            spectra.append((forward,backward))
        self.spectra=spectra
        self.diagnostics={'spectral_samples':count,'max_transverse_wavenumber_per_m':self.qmax,
                          'source_base_spectral_samples':base_count,'propagating_phase_samples':phase_count,
                          'phase_oversampling':phase_over,'maximum_phase_sampled_distance_m':self.max_phase_distance,
                          'spectral_oversampling':oversampling,'max_kernel_rows':max_rows,
                          'radial_samples':len(self.r),'inverse_cache_limit_mb':self.cache_bytes/1024**2}

    def _inverse(self,coefficients,orders,ro):
        result=np.zeros((len(coefficients),len(ro)),complex)
        same=self.inverse_cache is not None and np.array_equal(self.inverse_cache[0],ro)
        if not same: self.inverse_cache=None
        if not same and 3*len(ro)*len(self.q)*8<=self.cache_bytes:
            self.inverse_cache=(ro.copy(),bessel_kernels(ro[:,None]*self.q[None,:])); same=True
        for start in range(0,len(ro),self.chunk_size):
            stop=min(len(ro),start+self.chunk_size)
            kernels={l:k[start:stop] for l,k in self.inverse_cache[1].items()} if same else bessel_kernels(ro[start:stop,None]*self.q[None,:])
            for order in (0,1,2):
                indices=[ci for ci,l in enumerate(orders) if abs(l)==order]
                if not indices: continue
                inputs=np.column_stack([coefficients[ci]*self.wq*(1j**orders[ci])*order_sign(orders[ci])/(2*np.pi) for ci in indices])
                values=kernels[order]@inputs
                for vi,ci in enumerate(indices): result[ci,start:stop]=values[:,vi]
        return result

    def propagate(self,dz,radial_out=None,evanescent='decay',directions='forward'):
        if dz<0: raise ValueError('Negative dz is not supported')
        if dz>self.max_phase_distance*(1+1e-12)+1e-15:
            raise ValueError('Distance exceeds Hankel phase-sampled range; increase propagation.z_max_nm and rebuild spectrum')
        if evanescent not in ('decay','discard') or directions not in ('forward','both'):
            raise ValueError('Unknown spectral option')
        ro=self.r if radial_out is None else np.asarray(radial_out)
        coefficients,orders=[],[]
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
            for F in (Em,Hm):
                fr,fp,fz=F
                coefficients.extend([fr+1j*fp,fr-1j*fp,fz])
                orders.extend([int(1-m),int(-1-m),int(-m)])
        transformed=self._inverse(coefficients,orders,ro)
        Eout,Hout=[],[]
        for mi in range(len(self.modes)):
            for fi,output in enumerate((Eout,Hout)):
                plus,minus,long=transformed[mi*6+fi*3:mi*6+fi*3+3]
                output.append(np.array([(plus+minus)/2,(plus-minus)/(2j),long]))
        return np.asarray(Eout),np.asarray(Hout)


def propagate_modes(data,dz,cfg,radial_out=None):
    p=cfg['propagation']
    return HankelASM(data,cfg).propagate(dz,radial_out,p['evanescent'],p['directions'])


def propagate_run(out,cfg):
    """Standard analysis artifacts using radial modal propagation, no 2D FFT."""
    import json
    from vector_asm import reconstruct,modal_power,check_array_memory,propagation_z_grid
    from analysis import find_focus
    from configuration import write_json
    out=Path(out)
    with np.load(out/'near_field.npz',allow_pickle=False) as f: data={k:f[k] for k in f.files}
    p=cfg['propagation']; N=p['grid_size']; dx=p['grid_step_nm']*1e-9
    check_array_memory(N,kind='Cartesian display')
    axis=(np.arange(N)-N//2)*dx
    rmax=np.sqrt(2)*np.max(abs(axis))
    asm=HankelASM(data,cfg)
    dr=min(p.get('hankel_radial_step_nm',10.)*1e-9,dx,np.pi/asm.qmax)
    ro=np.linspace(0,rmax,int(np.ceil(rmax/dr))+1)
    z=propagation_z_grid(cfg)
    xz,yz,longitudinal,axis_values,peaks,powers=[],[],[],[],[],[]
    within=ro<=p['observation_half_width_nm']*1e-9
    phase_y=np.exp(-1j*np.asarray(data['modes'])*np.pi/2)[:,None,None]
    for zi in z:
        ep,hp=asm.propagate(float(zi-data['z_m']),ro,p['evanescent'],p['directions'])
        ex=np.sum(ep,axis=0); ey=np.sum(ep*phase_y,axis=0)
        ix,iy=np.sum(abs(ex)**2,axis=0),np.sum(abs(ey)**2,axis=0)
        xz.append(np.interp(abs(axis),ro,ix)); yz.append(np.interp(abs(axis),ro,iy))
        longitudinal.append(np.interp(abs(axis),ro,abs(ex[2])**2))
        axis_values.append(float(ix[0]))
        a=np.sum(abs(ep)**2,axis=(0,1)); b=np.sum(ep[0]*ep[1].conj(),axis=0)
        peaks.append(float(np.max((a+2*abs(b))[within])))
        powers.append(modal_power(ro,ep,hp))
    focus=find_focus(z,np.asarray(axis_values),cfg['illumination']['amplitude_V_per_m']**2,
                     p['focus_min_enhancement'],p['focus_min_prominence'],plane_peaks=peaks,min_dominance=p['focus_axis_dominance'])
    selected=focus if focus is not None else int(np.argmax(axis_values))
    ep,hp=asm.propagate(float(z[selected]-data['z_m']),ro,p['evanescent'],p['directions'])
    ef,hf=reconstruct(dict(r_m=ro,modes=data['modes'],E=ep,H=hp),axis,axis)
    np.savez_compressed(out/'propagated.npz',x_m=axis,y_m=axis,z_m=z,xz_E2=xz,yz_E2=yz,xz_Ez2=longitudinal,
                        axis_E2=axis_values,plane_peaks=peaks,power_W=powers,selected_index=selected,
                        focus_index=-1 if focus is None else focus,E=ef,H=hf)
    np.savez_compressed(out/'hankel_selected_modes.npz',r_m=ro,modes=data['modes'],z_m=z[selected],E=ep,H=hp)
    diagnostics={'method':'vector_modal_hankel',**asm.diagnostics,
                 'raw_radial_power_W':modal_power(data['r_m'],data['E'],data['H']),
                 'inverse_radial_step_m':float(ro[1]-ro[0]),'inverse_radial_extent_m':float(ro[-1]),
                 'power_W_definition':'net radial-disk power within inverse radial extent, not full-plane power',
                 'peak_search_definition':'maximum over azimuth and radius within configured observation disk',
                 'field_source_metadata':json.loads(str(data['metadata_json'])) if 'metadata_json' in data else {}}
    write_json(out/'propagation_config.json',cfg); write_json(out/'propagation_diagnostics.json',diagnostics)
    return diagnostics


def modal_plane_propagator(data,axis,cfg):
    """Small display-plane fields from the complete radial source, without FFT."""
    from vector_asm import reconstruct,check_array_memory
    p=cfg['propagation']; check_array_memory(len(axis),kind='Cartesian display')
    asm=HankelASM(data,cfg)
    extent=np.sqrt(2)*np.max(abs(axis))
    step=min(p.get('hankel_radial_step_nm',10.)*1e-9,p['grid_step_nm']*1e-9,np.pi/asm.qmax)
    ro=np.linspace(0,extent,int(np.ceil(extent/step))+1)
    def plane(dz):
        E,H=asm.propagate(dz,ro,p['evanescent'],p['directions'])
        return reconstruct(dict(r_m=ro,modes=data['modes'],E=E,H=H),axis,axis)
    return plane


def benchmark_run(out,cfg):
    from vector_asm import reconstruct,VectorASM
    from configuration import write_json
    from validation import relative_error
    out=Path(out)
    with np.load(out/'near_field.npz') as f: data={k:f[k] for k in f.files}
    p=cfg['propagation']; N=p['grid_size']; dx=p['grid_step_nm']*1e-9
    if (N//2-1)*dx<float(data['r_m'][-1]):
        raise ValueError('FFT benchmark requires a safe grid covering the full source extraction disk')
    from vector_asm import check_array_memory
    check_array_memory(N,p['zero_padding_factor'])
    hankel=HankelASM(data,cfg)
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
