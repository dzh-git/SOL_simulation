"""Solver-backed baselines and one-parameter convergence with resumable cases."""
from pathlib import Path
import copy
import json
import logging
import numpy as np
from configuration import write_json,normalize_optional_defaults
from illumination import beam_modes,slab_transmitted_modes,MODES,Z0
from vector_asm import VectorASM,reconstruct,propagate_run,modal_power


def relative_error(actual,reference):
    denominator=np.linalg.norm(reference)
    if denominator==0:
        return {'relative':None,'absolute_l2':float(np.linalg.norm(actual-reference))}
    return {'relative':float(np.linalg.norm(actual-reference)/denominator),'absolute_l2':float(np.linalg.norm(actual-reference))}


def prepare_case_directory(dest,cfg):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    path=dest/'config_snapshot.json'
    if path.exists():
        old=normalize_optional_defaults(json.loads(path.read_text(encoding='utf-8')))
        if any(old[k]!=cfg[k] for k in ('geometry','materials','illumination','simulation')):
            raise ValueError(f'Cannot resume {dest.name}: configuration mismatch')
        write_json(dest/'postprocess_config.json',cfg)
    elif any(dest.glob('*.npz')) or any(dest.glob('*.mph')):
        raise ValueError(f'Cannot resume {dest.name}: missing original configuration snapshot')
    else:
        write_json(path,cfg)


def observation_exports_match(dest,cfg):
    wanted=np.array([z*1e-9 for z in cfg['validation']['observation_z_nm'] if cfg['geometry']['ring_height_nm']<z<cfg['simulation']['output_air_nm']])
    for m in MODES:
        path=Path(dest)/f'mode_{m:+d}.npz'
        if not path.exists(): return False
        with np.load(path,allow_pickle=False) as saved:
            if 'observation_z_m' not in saved or not np.array_equal(saved['observation_z_m'],wanted): return False
    return True


def load_near(out):
    with np.load(Path(out)/'near_field.npz',allow_pickle=False) as d:
        return {k:d[k] for k in d.files}


def comparison(out,cfg,reference):
    d=load_near(out); r=d['r_m']; z=float(d['z_m'])
    E,H=reference(r,z,cfg)
    power=modal_power(r,E,H)
    actual=modal_power(r,d['E'],d['H'])
    return {'complex_E':relative_error(d['E'],E),'complex_H':relative_error(d['H'],H),
            'reference_power_W':power,'power_relative_error':abs(actual-power)/abs(power),
            'on_axis_transmission_complex':{'real':float(np.sum(d['E'][:,0,0]).real),'imag':float(np.sum(d['E'][:,0,0]).imag)},
            'reference_on_axis_complex':{'real':float(np.sum(E[:,0,0]).real),'imag':float(np.sum(E[:,0,0]).imag)}}


def compare_extended(short_dir,long_dir,cfg):
    d=load_near(short_dir); p=cfg['propagation']; N=p['grid_size']; dx=p['grid_step_nm']*1e-9
    axis=(np.arange(N)-N//2)*dx
    if p.get('method','fft')=='hankel':
        from vector_hankel import modal_plane_propagator
        propagate=modal_plane_propagator(d,axis,cfg)
    else:
        from vector_asm import check_array_memory
        check_array_memory(N,p['zero_padding_factor'])
        E,H=reconstruct(d,axis,axis,p['edge_taper_fraction'])
        asm=VectorASM(E,H,dx,cfg['illumination']['wavelength_nm']*1e-9,cfg['materials']['exit_n'],p['zero_padding_factor'])
        propagate=lambda dz:asm.propagate(dz,p['evanescent'],p['directions'])
    parts=[]
    for m in MODES:
        with np.load(Path(long_dir)/f'mode_{m:+d}.npz') as f:
            parts.append({k:f[k] for k in f.files})
    if len(parts[0]['observation_z_m'])==0:
        raise ValueError('No COMSOL observation planes available for validation')
    X,Y=np.meshgrid(axis,axis); mask=np.hypot(X,Y)<=p['observation_half_width_nm']*1e-9
    results=[]
    for zi,z in enumerate(parts[0]['observation_z_m']):
        reference={'r_m':parts[0]['r_m'],'modes':MODES,
                   'E':np.array([part['observations'][zi,:3] for part in parts]),
                   'H':np.array([part['observations'][zi,3:] for part in parts])}
        Er,Hr=reconstruct(reference,axis,axis)
        Ep,Hp=propagate(float(z-d['z_m']))
        Ir,Ip=np.sum(abs(Er)**2,axis=0),np.sum(abs(Ep)**2,axis=0)
        normalized=relative_error(Ip[mask]/Ir[mask].max(),Ir[mask]/Ir[mask].max())
        results.append({'z_m':float(z),'complex_E_relative_error':relative_error(Ep[:,mask],Er[:,mask])['relative'],
                        'complex_H_relative_error':relative_error(Hp[:,mask],Hr[:,mask])['relative'],
                        'normalized_intensity_relative_l2_error':normalized['relative'],
                        'peak_E2_relative_error':abs(float(Ip[mask].max()/Ir[mask].max())-1),
                        'axis_E2_comsol':float(Ir[N//2,N//2]),'axis_E2_ASM':float(Ip[N//2,N//2])})
    return results


def compare_sensitivity(nominal_dir,variant_dir,nominal_cfg,variant_cfg):
    """Direct one-parameter sensitivity on the same Cartesian coordinates."""
    from scipy.interpolate import RegularGridInterpolator
    p=nominal_cfg['propagation']; N=p['grid_size']; dx=p['grid_step_nm']*1e-9
    axis=(np.arange(N)-N//2)*dx; X,Y=np.meshgrid(axis,axis)
    mask=np.hypot(X,Y)<=p['observation_half_width_nm']*1e-9
    samples=[]
    for path,config in ((nominal_dir,nominal_cfg),(variant_dir,variant_cfg)):
        d=load_near(path); pp=config['propagation']; nn=pp['grid_size']; dd=pp['grid_step_nm']*1e-9
        ax=(np.arange(nn)-nn//2)*dd
        if pp.get('method','fft')=='hankel':
            from vector_hankel import modal_plane_propagator
            propagate=modal_plane_propagator(d,ax,config)
        else:
            from vector_asm import check_array_memory
            check_array_memory(nn,pp['zero_padding_factor'])
            E,H=reconstruct(d,ax,ax,pp['edge_taper_fraction'])
            asm=VectorASM(E,H,dd,config['illumination']['wavelength_nm']*1e-9,config['materials']['exit_n'],pp['zero_padding_factor'])
            propagate=lambda dz:asm.propagate(dz,pp['evanescent'],pp['directions'])
        planes=[]
        for z in np.asarray(nominal_cfg['validation']['observation_z_nm'])*1e-9:
            e,h=propagate(float(z-d['z_m']))
            if nn!=N or dd!=dx:
                points=np.stack([Y[mask],X[mask]],axis=-1)
                e=np.array([RegularGridInterpolator((ax,ax),v,bounds_error=True)(points) for v in e])
                h=np.array([RegularGridInterpolator((ax,ax),v,bounds_error=True)(points) for v in h])
            else:
                e,h=e[:,mask],h[:,mask]
            planes.append((e,h))
        samples.append(planes)
    results=[]
    for z,(er,hr),(ev,hv) in zip(nominal_cfg['validation']['observation_z_nm'],*samples):
        results.append({'z_m':z*1e-9,'complex_E_relative_change':relative_error(ev,er)['relative'],
                        'complex_H_relative_change':relative_error(hv,hr)['relative'],
                        'intensity_relative_l2_change':relative_error(np.sum(abs(ev)**2,axis=0),np.sum(abs(er)**2,axis=0))['relative']})
    return results


def validate(cfg,out,level='full'):
    from check_environment import run_check,start_client
    from main import run_case
    from analysis import analyze_run
    out=Path(out); report={'test_case_only':True,'level':level,'targets':cfg['validation'],'tests':{},'failures':[]}
    def save():
        write_json(out/'validation_results.json',report)
        lines=['# SOL validation report','',f'Case: {cfg["case_label"]}. All solver data are real COMSOL outputs.',
               '',f'Level: {level}. Results below distinguish measured errors from target criteria.','']
        for name,value in report['tests'].items():
            lines += [f'## {name}','', '```json',json.dumps(value,indent=2,ensure_ascii=False),'```','']
        if report['failures']: lines+=['## Failures','']+[f'- {v}' for v in report['failures']]
        lines += ['', '## Interpretation','',
                  'Uniform beam is a Maxwell-consistent finite angular spectrum. Slab reference uses TE/TM transfer matrices with all internal reflections for that same beam; finite substrate edge diffraction is present only in COMSOL.',
                  'Closed-box flux includes top, bottom, side and absorption. FFT diagnostics report backward contamination and edge truncation. A small test pattern is not an optimized SOL; absent focal metrics remain null.',
                  'Convergence entries are measured one-parameter sensitivities, not an extrapolated proof of asymptotic convergence. Failed engineering targets must be reviewed before production use.']
        (out/'validation_report.md').write_text('\n'.join(lines),encoding='utf-8')
    if level=='offline':
        import subprocess,sys
        result=subprocess.run([sys.executable,'-m','pytest','-q','--basetemp',str(out/'pytest_tmp')],capture_output=True,text=True)
        (out/'pytest.log').write_text(result.stdout+result.stderr,encoding='utf-8')
        report['tests']['unit_tests']={'returncode':result.returncode,'output':result.stdout.strip()}; save()
        if result.returncode: raise RuntimeError('Offline tests failed')
        return report
    from vector_asm import check_array_memory
    p=cfg['propagation']
    check_array_memory(p['grid_size'],p['zero_padding_factor'] if p.get('method','fft')=='fft' else 1,
                       kind='FFT' if p.get('method','fft')=='fft' else 'Cartesian display')
    run_check(out/'environment',cfg=cfg)
    client=start_client(cfg)
    def case(name,config):
        dest=out/name
        prepare_case_directory(dest,config)
        if (dest/'near_field.npz').exists() and (dest/'flux_summary.json').exists():
            old=json.loads((dest/'config_snapshot.json').read_text(encoding='utf-8'))
            logging.info('Reusing completed real solve %s',name)
            if not observation_exports_match(dest,config):
                from nearfield_export import export_one_mode,combine_exports
                for m in (1,-1):
                    model=client.load(dest/f'SOL_m{m:+d}.mph')
                    export_one_mode(model,config,dest,m); client.remove(model)
                combine_exports(config,dest)
            propagate_run(dest,config); analyze_run(dest,config)
        else:
            logging.info('Validation solve %s',name)
            run_case(client,config,dest)
        return dest
    try:
        uniform=copy.deepcopy(cfg); uniform['case_label']='VALIDATION_UNIFORM'
        uniform['geometry']['binary_pattern']='0'*len(cfg['geometry']['binary_pattern'])
        uniform['materials']['substrate_n']=cfg['materials']['incident_n']; uniform['materials']['substrate_k']=0
        u=case('01_uniform',uniform)
        uc=comparison(u,uniform,beam_modes)
        uc['ASM_multiple_planes']=compare_extended(u,u,uniform)
        report['tests']['1_environment_and_smoke']={'status':'real solve/save/complex export completed','path':str(u),'flux':json.loads((u/'flux_summary.json').read_text(encoding='utf-8'))}
        report['tests']['2_uniform_medium']=uc; save()
        slab=copy.deepcopy(cfg); slab['case_label']='VALIDATION_SUBSTRATE_ONLY'; slab['geometry']['binary_pattern']='0'*len(cfg['geometry']['binary_pattern'])
        sub=case('02_substrate',slab)
        sc=comparison(sub,slab,slab_transmitted_modes)
        sc['target_power_relative_error']=cfg['validation']['power_relative_tolerance']
        sc['power_target_pass']=sc['power_relative_error']<=cfg['validation']['power_relative_tolerance']
        sc['complex_E_target_pass']=sc['complex_E']['relative']<=cfg['validation']['field_relative_tolerance']
        sc['complex_H_target_pass']=sc['complex_H']['relative']<=cfg['validation']['field_relative_tolerance']
        report['tests']['3_substrate_transfer_matrix']=sc; save()
        rings=case('03_rings',cfg)
        report['tests']['4_small_rings']={'flux':json.loads((rings/'flux_summary.json').read_text(encoding='utf-8')),'metrics':json.loads((rings/'metrics.json').read_text(encoding='utf-8'))}; save()
        extended=copy.deepcopy(cfg); extended['case_label']='VALIDATION_EXTENDED_OUTPUT'
        extended['simulation']['output_air_nm']=max(cfg['simulation']['output_air_nm']+500,max(cfg['validation']['observation_z_nm'])+500)
        ext=case('04_extended',extended)
        cross=compare_extended(rings,ext,cfg)
        report['tests']['5_COMSOL_vs_vector_ASM']={'observation_disk_radius_m':cfg['propagation']['observation_half_width_nm']*1e-9,'planes':cross,
           'intensity_target_pass':bool(cross) and all(v['normalized_intensity_relative_l2_error']<=cfg['validation']['intensity_relative_tolerance'] for v in cross),
           'complex_E_target_pass':bool(cross) and all(v['complex_E_relative_error']<=cfg['validation']['field_relative_tolerance'] for v in cross),
           'complex_H_target_pass':bool(cross) and all(v['complex_H_relative_error']<=cfg['validation']['field_relative_tolerance'] for v in cross),
           'focus_and_FWHM':'Only applicable if both methods bracket an effective focus; multi-plane complex fields are the primary criterion for this test geometry'}; save()
        if level=='full':
            variants=[]
            def variant(name,section,key,value):
                v=copy.deepcopy(cfg); v['case_label']='CONVERGENCE_'+name; v[section][key]=value
                if name=='extraction_z':
                    # Sampling an upstream plane from a downstream near field is ill posed.
                    # The common COMSOL comparison planes remain unchanged.
                    v['propagation']['z_min_nm']=max(v['propagation']['z_min_nm'],value)
                variants.append((name,v,section,key,value))
            v=cfg['validation']; s=cfg['simulation']; p=cfg['propagation']
            variant('mesh','simulation','mesh_scale',s['mesh_scale']*v['mesh_refinement_scale'])
            variant('pml','simulation','pml_thickness_nm',s['pml_thickness_nm']*v['pml_thickness_scale'])
            variant('domain','simulation','radial_air_extension_nm',s['radial_air_extension_nm']+(cfg['geometry']['substrate_radius_nm']+s['radial_air_extension_nm'])*(v['domain_radius_scale']-1))
            variant('extraction_z','simulation','extraction_z_nm',s['extraction_z_nm']+v['extraction_shift_nm'])
            variant('extraction_radius','simulation','extraction_radius_nm',s['extraction_radius_nm']*0.9)
            variant('sampling','simulation','nearfield_step_nm',s['nearfield_step_nm']/2)
            # Re-export same solved states for extraction changes; those do not change physics.
            convergence=[]
            for name,config,section,key,value in variants:
                dest=out/f'convergence_{name}'
                if name in ('extraction_z','extraction_radius','sampling'):
                    from nearfield_export import export_one_mode,combine_exports
                    prepare_case_directory(dest,config)
                    if not (dest/'near_field.npz').exists() or not observation_exports_match(dest,config):
                        for m in (1,-1):
                            model=client.load(rings/f'SOL_m{m:+d}.mph')
                            export_one_mode(model,config,dest,m); client.remove(model)
                        combine_exports(config,dest)
                    propagate_run(dest,config); analyze_run(dest,config)
                else:
                    dest=case(f'convergence_{name}',config)
                convergence.append({'parameter':f'{section}.{key}','value':value,'comparison_to_extended':compare_extended(dest,ext,config),
                                    'sensitivity_to_nominal':compare_sensitivity(rings,dest,cfg,config)})
                report['tests']['6_convergence']=convergence.copy(); save()
            for name,changes in [('padding',{'zero_padding_factor':p['zero_padding_factor']+1}),('FFT_grid',{'grid_size':p['grid_size']*2,'grid_step_nm':p['grid_step_nm']/2})]:
                config=copy.deepcopy(cfg); config['propagation'].update(changes)
                convergence.append({'parameter':changes,'comparison_to_extended':compare_extended(rings,ext,config),
                                    'sensitivity_to_nominal':compare_sensitivity(rings,rings,cfg,config)})
                report['tests']['6_convergence']=convergence.copy(); save()
        if report['tests']['5_COMSOL_vs_vector_ASM']['intensity_target_pass']:
            if cfg['propagation'].get('method','fft')=='hankel':
                report['tests']['7_vector_modal_Hankel']={'status':'COMSOL comparison used Hankel propagation; full-aperture FFT benchmark not automatically allocated',
                    'reason':'Use a separate safe full-source FFT configuration for cross-method benchmarking'}
            else:
                from vector_hankel import benchmark_run
                report['tests']['7_vector_modal_Hankel']={name:benchmark_run(path,config) for name,path,config in [('uniform',u,uniform),('substrate',sub,slab),('rings',rings,cfg)]}
        report['tests']['validation_scope']={'status':'completed measured suite','hankel_method':'optional vector modal direct quadrature, separately compared with FFT; large-SOL efficiency remains unverified',
                                           'power_interpretation':'Finite-aperture top-plane transmission on a fixed homogeneous-air flux cylinder; closed balance includes net side power; no infinite-aperture extrapolation'}
        save()
        return report
    except Exception as error:
        report['failures'].append(str(error)); save(); raise
