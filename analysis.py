"""Optical metrics with separate |E|^2 and actual electromagnetic power."""
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from configuration import write_json
from vector_asm import poynting_z


def fwhm(x,values,peak_index=None):
    x,values=np.asarray(x),np.asarray(values)
    peak=int(np.argmax(values)) if peak_index is None else int(peak_index)
    half=values[peak]/2
    left=np.flatnonzero(values[:peak]<half)
    right=np.flatnonzero(values[peak+1:]<half)+peak+1
    if not len(left) or not len(right) or half<=0:
        return None
    l,r=int(left[-1]),int(right[0])
    xl=x[l]+(half-values[l])*(x[l+1]-x[l])/(values[l+1]-values[l])
    xr=x[r-1]+(half-values[r-1])*(x[r]-x[r-1])/(values[r]-values[r-1])
    return float(xr-xl)


def find_focus(z,axis_E2,incident_E2,min_enhancement=1.15,min_prominence=0.05,plane_peaks=None,min_dominance=0.):
    v=np.asarray(axis_E2)
    peaks,_=find_peaks(v,prominence=min_prominence*max(float(v.max()),1e-300))
    peaks=[p for p in peaks if v[p]>=incident_E2*min_enhancement and (plane_peaks is None or v[p]>=min_dominance*plane_peaks[p])]
    return int(max(peaks,key=lambda p:v[p])) if peaks else None


def validate_analysis_provenance(out,cfg):
    import json
    out=Path(out); source=out/'propagation_config.json'
    if not source.exists(): source=out/'config_snapshot.json'
    if not source.exists(): raise ValueError('Run propagate before analyze: missing propagation provenance')
    from configuration import normalize_optional_defaults
    original=normalize_optional_defaults(json.loads(source.read_text(encoding='utf-8')))
    analysis_only={'signal_radius_nm','background_inner_radius_nm','background_outer_radius_nm','observation_half_width_nm'}
    if any(original['propagation'][key]!=value for key,value in cfg['propagation'].items() if key not in analysis_only):
        raise ValueError('Propagation/focus parameters changed; run --stage propagate before analyze')


def analyze_run(out,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.signal import argrelmin
    out=Path(out); figdir=out/'figures'; figdir.mkdir(exist_ok=True)
    validate_analysis_provenance(out,cfg)
    with np.load(out/'propagated.npz') as d:
        data={k:d[k] for k in d.files}
    x,y,z=data['x_m'],data['y_m'],data['z_m']; E,H=data['E'],data['H']
    N=len(x); I=np.sum(abs(E)**2,axis=0); S=poynting_z(E,H)
    X,Y=np.meshgrid(x,y); R=np.hypot(X,Y)
    p=cfg['propagation']; spacing=x[1]-x[0]
    signal=R<=p['signal_radius_nm']*1e-9
    background=(R>=p['background_inner_radius_nm']*1e-9)&(R<=p['background_outer_radius_nm']*1e-9)
    focus=int(data['focus_index']); selected=int(data['selected_index']); valid=focus>=0
    fw_x=fwhm(x,I[N//2],peak_index=N//2) if valid else None
    fw_y=fwhm(y,I[:,N//2],peak_index=N//2) if valid else None
    # First minima of the actual x/y cuts define an elliptical main-lobe exclusion.
    def first_minimum(v):
        minima=argrelmin(v[N//2:])[0]
        return float(x[N//2+minima[0]]) if len(minima) else None
    rx,ry=first_minimum(I[N//2]),first_minimum(I[:,N//2])
    sidelobe=None
    if valid and rx and ry:
        mask=(X/rx)**2+(Y/ry)**2>1
        mask&=R<=p['observation_half_width_nm']*1e-9
        sidelobe=float(I[mask].max()/I[N//2,N//2]) if np.any(mask) else None
    incident=cfg['illumination']['amplitude_V_per_m']**2
    fluxpath=out/'flux_summary.json'
    import json
    flux=json.loads(fluxpath.read_text(encoding='utf-8')) if fluxpath.exists() else {}
    Pin=flux.get('incident_power_W')
    signal_power=float(np.sum(S[signal])*spacing**2)
    longitudinal=float(np.sum(abs(E[2])**2)/max(float(np.sum(I)),1e-300))
    depth=fwhm(z,data['axis_E2'],peak_index=focus) if valid else None
    metrics={
        'case_label':cfg['case_label'],'valid_focus':valid,
        'focus_status':'Interior on-axis peak satisfying enhancement/prominence/dominance criteria' if valid else 'No validated focusing region found in the scanned z interval',
        'focal_z_from_substrate_m':float(z[focus]) if valid else None,
        'FWHM_x_m':fw_x,'FWHM_y_m':fw_y,
        'FWHM_x_over_lambda':fw_x/(cfg['illumination']['wavelength_nm']*1e-9) if fw_x else None,
        'FWHM_y_over_lambda':fw_y/(cfg['illumination']['wavelength_nm']*1e-9) if fw_y else None,
        'peak_E2_V2_per_m2':float(I[N//2,N//2]) if valid else None,
        'peak_enhancement_over_incident_waist_E2':float(I[N//2,N//2]/incident) if valid else None,
        'maximum_scanned_axis_E2_V2_per_m2':float(np.max(data['axis_E2'])),
        'maximum_scanned_plane_E2_V2_per_m2':float(np.max(data['plane_peaks'])),
        'signal_power_at_display_plane_W':signal_power,
        'signal_to_background_mean_E2_at_display_plane':float(np.mean(I[signal])/np.mean(I[background])) if np.mean(I[background])>0 else None,
        'depth_of_focus_m':depth,'maximum_sidelobe_to_main_peak':sidelobe,
        'total_transmission':flux.get('transmission'),
        'focusing_efficiency_signal_power_over_incident':signal_power/Pin if valid and Pin else None,
        'signal_to_background_mean_E2':float(np.mean(I[signal])/np.mean(I[background])) if valid and np.mean(I[background])>0 else None,
        'energy_conservation_relative_error':flux.get('energy_conservation_relative_error'),
        'longitudinal_E2_fraction_at_display_plane':longitudinal,
        'display_plane_z_m':float(z[selected]),'display_plane_is_focus':valid,
        'definitions':{
            'focal_distance':'z=0 at substrate exit surface; local peak of on-axis |E|^2 in requested scan, with configured significance checks',
            'FWHM':'Nearest left/right crossings of half central peak on Cartesian x and y cuts; null if no enclosing crossings',
            'depth_of_focus':'Axial nearest half-maximum crossings around the selected peak; null if scan does not bracket them',
            'sidelobe':'Maximum |E|^2 outside ellipse through first minima on x/y, within observation disk; null if minima absent',
            'power':'0.5 Re(E cross H*) integrated with Cartesian dx dy or azimuthally integrated pi r dr sum_m',
            'transmission':'Aperture-limited net top flux on recorded homogeneous-air cylinder / incident bottom beam power; net lateral flux separately reported. Not infinite-plane total transmission.',
            'signal_region_radius_m':p['signal_radius_nm']*1e-9,
            'background_region_radii_m':[p['background_inner_radius_nm']*1e-9,p['background_outer_radius_nm']*1e-9],
            'energy_error':'Closed physical-domain outward net total flux plus volume absorption, divided by incident beam power'}
    }
    write_json(out/'metrics.json',metrics)
    limit=p['observation_half_width_nm']*1e-9
    mask=np.abs(x)<=limit
    for name,array in [('xz',data['xz_E2']),('yz',data['yz_E2']),('xz_longitudinal',data['xz_Ez2'])]:
        fig,ax=plt.subplots(figsize=(6,5)); im=ax.pcolormesh(x[mask]*1e6,z*1e6,array[:,mask],shading='auto',cmap='inferno')
        ax.set(xlabel=f'{name[0]} (um)',ylabel='z from substrate (um)',title=f'{name}: |E|² (V²/m²)')
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(figdir/f'{name}.png',dpi=150); plt.close(fig)
    for name,array,title in [('xy_E2',I,'|E|² (V²/m²)'),('xy_Sz',S,'Sz (W/m²)'),('xy_Ez2',abs(E[2])**2,'|Ez|² (V²/m²)')]:
        fig,ax=plt.subplots(figsize=(5,4)); im=ax.pcolormesh(x[mask]*1e6,y[mask]*1e6,array[np.ix_(mask,mask)],shading='auto',cmap='inferno')
        ax.set(xlabel='x (um)',ylabel='y (um)',title=f'{title}, z={z[selected]*1e6:.3f} um'+(' (focus)' if valid else ' (diagnostic plane)'),aspect='equal')
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(figdir/f'{name}.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot(z*1e6,data['axis_E2']); ax.set(xlabel='z from substrate (um)',ylabel='On-axis |E|² (V²/m²)',title=metrics['focus_status']); fig.tight_layout(); fig.savefig(figdir/'axis_intensity.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot(x*1e6,I[N//2],label='x cut'); ax.plot(y*1e6,I[:,N//2],label='y cut'); ax.set(xlim=(-limit*1e6,limit*1e6),xlabel='Position (um)',ylabel='|E|² (V²/m²)',title='Selected plane cuts and sidelobes'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'plane_cuts.png',dpi=150); plt.close(fig)
    return metrics
