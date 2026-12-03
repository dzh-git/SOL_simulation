"""Complex total fields only; ewfd.Ephi avoids covariant dependent-variable trap."""
from pathlib import Path
import json
import csv
import numpy as np
from illumination import MODES, beam_modes,beam_quadrature
from vector_asm import modal_power
from comsol_builder import dimensions,flux_surfaces
from configuration import write_json

EXPRESSIONS=['ewfd.Er','ewfd.Ephi','ewfd.Ez','ewfd.Hr','ewfd.Hphi','ewfd.Hz']


def interpolate(model,r,z,expressions=EXPRESSIONS,selection=None):
    """No extrapolation: every requested point must be in a solved domain."""
    import jpype
    r,z=np.broadcast_arrays(np.asarray(r,float),np.asarray(z,float))
    coords=np.vstack([r.ravel(),z.ravel()])
    j=model.java; tag='python_interp'
    if tag in list(j.result().numerical().tags()): j.result().numerical().remove(tag)
    j.result().numerical().create(tag,'Interp')
    node=j.result().numerical(tag)
    try:
        node.set('expr',expressions); node.set('data','dset1')
        node.set('edim','2'); node.set('ext',0.0); node.set('matherr','on')
        # Setting edim resets a solution dataset's geometric selection in 6.4.
        if selection: node.selection().named(selection)
        else: node.selection().all()
        node.setInterpolationCoordinates(jpype.JArray(jpype.JDouble,2)(coords.tolist()))
        real=np.asarray(node.getData(),float)
        imag=np.asarray(node.getImagData(),float) if node.isComplex() else np.zeros_like(real)
        values=(real+1j*imag).reshape((len(expressions),-1))
        if values.shape[-1]!=r.size or not np.all(np.isfinite(values)):
            raise ValueError(f'COMSOL returned invalid interpolation data: shape={values.shape}, requested={r.size}, finite={np.isfinite(values).sum()}/{values.size}')
        return values.reshape((len(expressions),*r.shape))
    finally:
        j.result().numerical().remove(tag)


def export_one_mode(model,cfg,out,m):
    out=Path(out); s=cfg['simulation']; d=dimensions(cfg)
    r=np.linspace(0,s['extraction_radius_nm']*1e-9,int(np.ceil(s['extraction_radius_nm']/s['nearfield_step_nm']))+1)
    # Evaluate infinitesimally off the singular cylindrical axis; enforce exact regularity below.
    sample_r=r.copy(); sample_r[0]=1e-12
    values=interpolate(model,sample_r,s['extraction_z_nm']*1e-9)
    E,H=values[:3],values[3:]
    for field in (E,H):
        field[1,0]=-1j*m*field[0,0]; field[2,0]=0
    eps=1e-12
    fd=flux_surfaces(cfg)
    fluxr=np.linspace(eps,fd['R'],int(np.ceil(fd['R']/(s['nearfield_step_nm']*1e-9)))+1)
    top=interpolate(model,fluxr,fd['top'])
    bottom=interpolate(model,fluxr,fd['bottom'])
    sidez=np.linspace(fd['bottom'],fd['top'],max(2,int(np.ceil((fd['top']-fd['bottom'])/(s['nearfield_step_nm']*1e-9)))+1))
    side=interpolate(model,fd['R'],sidez)
    # Maps used for genuine field visualization and comparison, never synthetic substitutes.
    mapr=np.linspace(eps,d['R']-eps,int(np.ceil(d['R']/(s['map_step_nm']*1e-9)))+1)
    mapz=np.linspace(d['bottom']+eps,d['top']-eps,int(np.ceil((d['top']-d['bottom'])/(s['map_step_nm']*1e-9)))+1)
    RR,ZZ=np.meshgrid(mapr,mapz)
    mapped=interpolate(model,RR,ZZ)
    observations=np.array([z*1e-9 for z in cfg['validation']['observation_z_nm'] if cfg['geometry']['ring_height_nm']<z<s['output_air_nm']])
    obs=np.array([interpolate(model,sample_r,z) for z in observations])
    # Sample physical absorption on the same r-z quadrature, exact zero for configured lossless cases.
    absorption=None
    if cfg['materials']['ring_k']==0 and cfg['materials']['substrate_k']==0:
        absorption=0.
    else:
        # Volume integration via documented COMSOL numerical integration, including revolved 2pi r.
        j=model.java; tag='absorption_integral'
        j.result().numerical().create(tag,'IntSurface'); node=j.result().numerical(tag)
        node.selection().named('physical_domains'); node.set('expr','ewfd.Qh'); node.set('data','dset1'); node.set('intvolume','on')
        absorption=float(np.asarray(node.getReal()).sum()); j.result().numerical().remove(tag)
    np.savez_compressed(out/f'mode_{m:+d}.npz',r_m=r,E=E,H=H,flux_r_m=fluxr,top=top,bottom=bottom,
                        side_z_m=sidez,side=side,map_r_m=mapr,map_z_m=mapz,map_fields=mapped,
                        observation_z_m=observations,observations=obs,absorption_W=absorption)


def combine_exports(cfg,out):
    out=Path(out)
    parts=[]
    for m in MODES:
        with np.load(out/f'mode_{m:+d}.npz',allow_pickle=False) as f:
            parts.append({key:f[key] for key in f.files})
    r=parts[0]['r_m']; E=np.array([v['E'] for v in parts]); H=np.array([v['H'] for v in parts])
    metadata={'source':'Real COMSOL EWFD solve via mph/Java','time_factor':'exp(+i omega t)',
              'modal_factor':'exp(-i m phi)','field_type':'complex total E/H, ewfd.Er/Ephi/Ez and ewfd.Hr/Hphi/Hz; background included exactly once by COMSOL',
              'coordinate_units':'m','E_units':'V/m','H_units':'A/m','origin':'substrate exit z=0',
              'normalization':'each m mode is half the coherent incident linear polarization, incident waist on-axis Ex or Ey equals configured amplitude',
              'wavelength_m':cfg['illumination']['wavelength_nm']*1e-9,
              'incident_amplitude_V_per_m':cfg['illumination']['amplitude_V_per_m'],
              'embedding_n':cfg['materials']['exit_n'],'beam_type':cfg['illumination']['beam_type']}
    q,a,b,weights,k=beam_quadrature(cfg)
    metadata['incident_spectrum_quadrature']={'q_per_m':q.tolist(),'weights_V_per_m':weights.tolist(),
         'max_sample_sin_theta':float(a.max()),'phase_reference_z_m':cfg['illumination']['waist_z_nm']*1e-9,
         'polarization':cfg['illumination']['polarization']}
    np.savez_compressed(out/'near_field.npz',r_m=r,z_m=cfg['simulation']['extraction_z_nm']*1e-9,modes=MODES,E=E,H=H,metadata_json=json.dumps(metadata))
    write_json(out/'near_field_metadata.json',metadata)
    with (out/'near_field.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); columns=['r_m','z_m','mode']
        columns += [f'{c}_{part}' for c in ['Er','Ephi','Ez','Hr','Hphi','Hz'] for part in ['real','imag']]
        writer.writerow(columns)
        for mi,m in enumerate(MODES):
            values=np.vstack([E[mi],H[mi]])
            for ri,rad in enumerate(r):
                writer.writerow([rad,cfg['simulation']['extraction_z_nm']*1e-9,int(m)]+[v for c in values[:,ri] for v in (c.real,c.imag)])
    fr=parts[0]['flux_r_m']
    top=np.array([v['top'] for v in parts]); bottom=np.array([v['bottom'] for v in parts]); side=np.array([v['side'] for v in parts])
    fd=flux_surfaces(cfg)
    Ei,Hi=beam_modes(fr,fd['bottom'],cfg)
    Pin=modal_power(fr,Ei,Hi)
    Ptop=modal_power(fr,top[:,:3],top[:,3:]); Pbottom=modal_power(fr,bottom[:,:3],bottom[:,3:])
    sz=parts[0]['side_z_m']; sr=np.real(np.sum(side[:,1]*side[:,5].conj()-side[:,2]*side[:,4].conj(),axis=0))
    trap=getattr(np,'trapezoid',np.trapz)
    Pside=float(np.pi*fd['R']*trap(sr,sz))
    Et,Ht=beam_modes(fr,fd['top'],cfg)
    Es,Hs=beam_modes(np.full_like(sz,fd['R']),sz,cfg)
    inc_side=float(np.pi*fd['R']*trap(np.real(np.sum(Es[:,1]*Hs[:,2].conj()-Es[:,2]*Hs[:,1].conj(),axis=0)),sz))
    inc_top=modal_power(fr,Et,Ht)
    absorbed=float(sum(v['absorption_W'] for v in parts))
    summary={'incident_power_W':Pin,'top_net_power_W':Ptop,'bottom_net_plus_z_power_W':Pbottom,
             'reflected_power_W':Pin-Pbottom,'side_outward_power_W':Pside,'absorbed_power_W':absorbed,
             'transmission':Ptop/Pin,'reflection':(Pin-Pbottom)/Pin,'side_fraction':Pside/Pin,'absorption_fraction':absorbed/Pin,
             'closed_net_flux_W':Ptop-Pbottom+Pside,
             'energy_conservation_relative_error':abs(Ptop-Pbottom+Pside+absorbed)/Pin,
             'flux_cylinder':{'radius_m':fd['R'],'bottom_z_m':fd['bottom'],'top_z_m':fd['top'],'rule':'midpoint of homogeneous air bands, wholly inside physical domain'},
             'incident_only_top_power_W':inc_top,'incident_only_side_power_W':inc_side,
             'incident_only_balance_relative_error':abs(inc_top-Pin+inc_side)/Pin,
             'incident_only_side_fraction':inc_side/Pin,
             'note':'T is aperture-limited net top flux at the recorded cylinder, not an extrapolation to infinite-plane transmission. Net side flux is retained in balance and can include background beam divergence. R is incident minus net bottom flux and approximates reflected power only when finite-aperture incident side flux/interference are negligible. Modal integration includes azimuthal orthogonality and 2pi r.'}
    write_json(out/'flux_summary.json',summary)
    plot_nearfield(cfg,out,parts,E,H)
    return summary


def plot_nearfield(cfg,out,parts,E,H):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=out/'figures'; figdir.mkdir(exist_ok=True)
    r=parts[0]['r_m']*1e6
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for mi,m in enumerate(MODES):
        for ci,name in enumerate(['Er','Ephi','Ez']):
            axes[0,ci].plot(r,abs(E[mi,ci]),label=f'm={m:+d}'); axes[1,ci].plot(r,np.angle(E[mi,ci]),label=f'm={m:+d}')
            axes[0,ci].set(title=name+' amplitude',ylabel='V/m'); axes[1,ci].set(title=name+' phase',ylabel='rad',xlabel='r (um)')
    axes[0,0].legend(); fig.tight_layout(); fig.savefig(figdir/'nearfield_amplitude_phase.png',dpi=150); plt.close(fig)
    flux=.5*np.real(np.sum(E[:,0]*H[:,1].conj()-E[:,1]*H[:,0].conj(),axis=0))
    fig,ax=plt.subplots(); ax.plot(r,flux); ax.set(xlabel='r (um)',ylabel='Azimuthal mean Sz (W/m²)'); fig.tight_layout(); fig.savefig(figdir/'nearfield_Sz.png',dpi=150); plt.close(fig)
    fields=np.array([part['map_fields'] for part in parts])
    # Coherent cylindrical modal sum at phi=0; not a rotated scalar intensity.
    intensity=np.sum(abs(np.sum(fields[:,:3],axis=0))**2,axis=0)
    fig,ax=plt.subplots(figsize=(7,4)); im=ax.pcolormesh(parts[0]['map_r_m']*1e6,parts[0]['map_z_m']*1e6,intensity,shading='auto',cmap='inferno')
    ax.set(xlabel='r at phi=0 (um)',ylabel='z (um)',title='Real COMSOL total |E|² (V²/m²)'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(figdir/'comsol_near_field_rz.png',dpi=150); plt.close(fig)
