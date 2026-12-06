"""Reuse frozen VIE currents; independently project RCWA internal currents.

No forward VIE rerun and no COMSOL call. RCWA currents use the full reference
band before projection to stored VIE orders and exact axial cell averages.
"""
from pathlib import Path
import argparse
import gc
import json
import os
import subprocess
import sys
import time
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import psutil
from scipy.constants import c,epsilon_0
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.comsol_backend.worker import new_run
from solopt.configuration import write_json,signature
from solopt.response_database.store import file_hash
from solopt.coupling.rcwa1d import RCWA1D
from solopt.coupling.current_validation import (rcwa_projected_polarization,vie_region_polarization,
    physical_polarization,current_errors,rcwa_material_current_factors,vie_material_current_factors,
    material_current_errors,clipped_segments)

CASES=[('TM','10101010101010101'),('TE','01000111110000010'),('TE','10110111110001101'),
       ('TM','01000111110000010'),('TM','10110111110001101')]


def require_current_identity(reconstructed,saved,edges,scale,solve_relative_residual):
    check=current_errors(reconstructed,saved,edges,scale)
    budget=max(100*solve_relative_residual,1e-7)
    if check['relative_L2'] is None or check['relative_L2']>budget:
        raise ValueError(f'Saved current identity failed: {check["relative_L2"]}, budget={budget}')
    check.update(passed=True,relative_budget=budget)
    return check


def current_verdict(band_errors,band_reference_changes,unfiltered_errors,unfiltered_reference_changes):
    def below(values,tolerance):
        return bool(values) and all(v is not None and np.isfinite(v) and 0<=v<=tolerance for v in values)
    band=below(band_errors,.01) and below(band_reference_changes,.001)
    full=below(unfiltered_errors,.01);full_reference=below(unfiltered_reference_changes,.001)
    return {'diagnostic_schema_version':2,'compared_VIE_space':{'harmonics_total':241,'axial_cells':128},
        'bandlimited_current_working_target_passed':bool(band),
        'unfiltered_current_target_passed':bool(full),
        'unfiltered_reference_working_budget_passed':bool(full_reference),
        'internal_current_working_target_passed':bool(band and full and full_reference),
        'scope_note':'Bandlimited agreement is not acceptance of the unfiltered material current; all comparisons remain axial-cell averages.'}


def worker(request_path):
    r=json.loads(Path(request_path).read_text(encoding='utf8'));source=Path(r['prototype']);out=Path(r['output'])
    original=json.loads((source/'request.json').read_text(encoding='utf8'))
    frozen=json.loads((source/'frozen_predictions.json').read_text(encoding='utf8'))['sha256']
    levels=r['reference_harmonics'];records=[];bank={};source_checks=[]
    try:
        for pol,code in CASES:
            task=dict(original['source_task'],pattern=code);cfg=task['config'];p=cfg['physics'];g=cfg['geometry']
            dr=g['cell_width_nm']*1e-9;height=g['ring_height_nm']*1e-9
            name=f'{pol}_{code}_N241_Z128';path=source/name/'prediction.npz'
            inputs=json.loads((source/name/'inputs.json').read_text(encoding='utf8'))
            prediction_info=json.loads((source/name/'prediction_info.json').read_text(encoding='utf8'))
            if signature(inputs['task'])!=signature(task):raise ValueError('Frozen prediction input/task mismatch')
            digest=file_hash(path)
            if digest!=frozen[str(path.relative_to(source))]:raise ValueError('Frozen VIE prediction hash mismatch')
            with np.load(path,allow_pickle=False) as f:
                data={k:np.array(f[k]) for k in ('orders','z_cells_m','polarization_coefficients','internal_E_coefficients')}
                stored_j=np.array(f['current_density_coefficients_A_per_m2'])
            if not np.array_equal(data['orders'],np.arange(-120,121)) or len(data['z_cells_m'])!=128:
                raise ValueError('Frozen N241/Z128 file does not contain the declared discretization')
            edges=np.linspace(0,height,len(data['z_cells_m'])+1)
            if not np.allclose((edges[:-1]+edges[1:])/2,data['z_cells_m'],rtol=0,atol=1e-18):
                raise ValueError('Stored VIE axial cells do not match the declared uniform cells')
            scale=abs((p['ring_n']**2-p['incident_n']**2)*p['amplitude_V_per_m'])
            factor=1j*2*np.pi*c/(p['wavelength_nm']*1e-9)*epsilon_0
            if not np.allclose(stored_j,factor*data['polarization_coefficients'],rtol=1e-12,atol=1e-12):
                raise ValueError('Stored physical J and polarization P identity mismatch')
            windows={'full_relief':None,'central9':(-4.5*dr,4.5*dr),'target':(-.5*dr,.5*dr)}
            vie={k:vie_region_polarization(task,data,w) for k,w in windows.items()}
            saved=physical_polarization(data['polarization_coefficients'])
            identity=require_current_identity(vie['full_relief'],saved,edges,scale,prediction_info['solve_info']['relative_residual'])
            vie['full_relief']=saved # compare the actual frozen unknowns, not only their reconstruction
            source_checks.append({'case':pol+'_'+code,'prediction_sha256':digest,
                'stored_P_vs_region_reconstruction':identity,'physical_J_identity_passed':True})
            bank[pol+'_'+code]={'vie':vie,'reference':{},'edges':edges,'scale':scale,
                'vie_factors':vie_material_current_factors(task,data),'reference_factors':{},'source_orders':{}}
            bank[pol+'_'+code]['orders']=data['orders'].copy()
            bank[pol+'_'+code]['factor']=factor
            folder=out/(pol+'_'+code);folder.mkdir()
            np.savez_compressed(folder/'VIE_saved_currents.npz',orders=data['orders'],z_edges_m=edges,
                saved_full_J=factor*saved,**{k+'_J':factor*v for k,v in vie.items()},
                metadata_json=json.dumps({'source':'Frozen input-only VIE prediction; no rerun',
                    'source_sha256':digest,'regional_definition':'form material-region source before projection'}))
            previous=None;convergence=[];physical_convergence=[];physical_comparisons=[];previous_factors=None
            for n in levels:
                reference=RCWA1D.from_task(task,pol,n)
                factors=rcwa_material_current_factors(reference,edges)
                bank[pol+'_'+code]['period']=reference.period_m
                bank[pol+'_'+code]['segments']=reference.segments
                bank[pol+'_'+code]['source_orders'][n]=reference.orders.copy()
                bank[pol+'_'+code]['reference_factors'][n]=factors
                physical_comparisons.append({'reference_harmonics':n,'regions':{k:material_current_errors(
                    bank[pol+'_'+code]['vie_factors'],data['orders'],factors,reference.orders,reference.period_m,
                    clipped_segments(reference.segments,w),edges,scale) for k,w in windows.items()}})
                if previous_factors is not None:
                    physical_convergence.append({'harmonics':[previous_factors[0],n],'regions':{k:material_current_errors(
                        previous_factors[2],previous_factors[1],factors,reference.orders,reference.period_m,
                        clipped_segments(reference.segments,w),edges,scale) for k,w in windows.items()}})
                projected={k:rcwa_projected_polarization(reference,data['orders'],edges,w) for k,w in windows.items()}
                comparison={k:current_errors(vie[k],value,edges,scale) for k,value in projected.items()}
                if previous is not None:
                    convergence.append({'harmonics':[previous[0],n],
                        'regions':{k:current_errors(previous[1][k],value,edges,scale) for k,value in projected.items()}})
                np.savez_compressed(folder/f'RCWA{n}_projected_currents.npz',orders=data['orders'],z_edges_m=edges,
                    material_current_factor_coefficients=factors,source_orders=reference.orders,
                    **{k+'_J':factor*v for k,v in projected.items()},
                    metadata_json=json.dumps({'source':'Independent RCWA material currents, NOT COMSOL',
                        'reference_harmonics':n,'target_band_total':len(data['orders']),
                        'axial_projection':'exact cell average of face-referenced mode exponentials',
                        'TM_normal_rule':'(1-eps_air/eps_ring) D_normal'}))
                bank[pol+'_'+code]['reference'][n]=projected
                row={'polarization':pol,'pattern':code,'reference_harmonics':n,'target_harmonics':len(data['orders']),
                     'axial_cells':len(edges)-1,'comparisons':comparison,'RCWA_power':reference.power}
                records.append(row);previous=(n,projected)
                previous_factors=(n,reference.orders.copy(),factors)
                write_json(out/'progress.json',{'cases':records,'source_checks':source_checks,'new_FEM_solves':0})
                print(f'{pol} {code} RCWA{n}: full current error={comparison["full_relief"]["relative_L2"]:.6g}',flush=True)
                del reference;gc.collect()
            write_json(folder/'summary.json',{'rows':[v for v in records if v['polarization']==pol and v['pattern']==code],
                'internal_current_reference_convergence':convergence})
            bank[pol+'_'+code]['convergence']=convergence
            bank[pol+'_'+code]['physical_convergence']=physical_convergence
            bank[pol+'_'+code]['physical_comparisons']=physical_comparisons
        pairs=[]
        for pol in ('TE','TM'):
            a=bank[pol+'_01000111110000010'];b=bank[pol+'_10110111110001101'];edges=a['edges'];scale=a['scale']
            if not np.array_equal(a['orders'],b['orders']) or not np.array_equal(a['edges'],b['edges']):
                raise ValueError('A/B current differences require identical frequency/axial spaces')
            difference={k:b['vie'][k]-a['vie'][k] for k in a['vie']};previous=None;rows=[];changes=[]
            for n in levels:
                ref={k:b['reference'][n][k]-a['reference'][n][k] for k in difference}
                rows.append({'reference_harmonics':n,'regions':{k:current_errors(difference[k],v,edges,scale) for k,v in ref.items()}})
                if previous is not None:
                    changes.append({'harmonics':[previous[0],n],
                        'regions':{k:current_errors(previous[1][k],v,edges,scale) for k,v in ref.items()}})
                np.savez_compressed(out/f'AB_delta_{pol}_RCWA{n}.npz',z_edges_m=edges,
                    **{'VIE_'+k+'_delta_P':v for k,v in difference.items()},
                    **{'RCWA_'+k+'_delta_P':v for k,v in ref.items()},
                    metadata_json=json.dumps({'definition':'B-A complex vector current; same fixed scale and Fourier/axial space',
                        'P_to_J_factor_real_imag':[float(a['factor'].real),float(a['factor'].imag)],
                        'note':'regional material source formed before Fourier truncation'}))
                previous=(n,ref)
            unfiltered=[];unfiltered_convergence=[];previous_factor_delta=None
            for n in levels:
                delta=b['reference_factors'][n]-a['reference_factors'][n]
                target_orders=a['orders'];source_orders=a['source_orders'][n]
                regional_windows={'central9':(-4.5*dr,4.5*dr),'target':(-.5*dr,.5*dr)}
                unfiltered.append({'reference_harmonics':n,'regions':{k:material_current_errors(
                    b['vie_factors']-a['vie_factors'],target_orders,delta,source_orders,a['period'],
                    clipped_segments(a['segments'],w),edges,scale) for k,w in regional_windows.items()}})
                if previous_factor_delta is not None:
                    unfiltered_convergence.append({'harmonics':[previous_factor_delta[0],n],
                        'regions':{k:material_current_errors(previous_factor_delta[2],previous_factor_delta[1],delta,source_orders,
                            a['period'],clipped_segments(a['segments'],w),edges,scale) for k,w in regional_windows.items()}})
                previous_factor_delta=(n,source_orders,delta)
            pairs.append({'polarization':pol,'comparisons':rows,'difference_reference_convergence':changes,
                'unfiltered_material_current_differences':unfiltered,'unfiltered_difference_reference_convergence':unfiltered_convergence})
        final=[v for v in records if v['reference_harmonics']==levels[-1]]
        reference_convergence={k:v['convergence'] for k,v in bank.items()}
        # Working engineering targets are explicitly separate from user acceptance.
        band_errors=[r['relative_L2'] for v in final for r in v['comparisons'].values()]
        band_errors.extend(v['relative_L2'] for p in pairs for v in p['comparisons'][-1]['regions'].values())
        band_reference=[r['relative_L2'] for v in reference_convergence.values() for r in v[-1]['regions'].values()]
        band_reference.extend(v['relative_L2'] for p in pairs for v in p['difference_reference_convergence'][-1]['regions'].values())
        full_errors=[v['relative_L2'] for b in bank.values() for v in b['physical_comparisons'][-1]['regions'].values()]
        full_errors.extend(v['relative_L2'] for p in pairs for v in p['unfiltered_material_current_differences'][-1]['regions'].values())
        full_reference=[v['relative_L2'] for b in bank.values() for v in b['physical_convergence'][-1]['regions'].values()]
        full_reference.extend(v['relative_L2'] for p in pairs for v in p['unfiltered_difference_reference_convergence'][-1]['regions'].values())
        verdict=current_verdict(band_errors,band_reference,full_errors,full_reference)
        write_json(out/'summary.json',{'source':'Saved input-only VIE versus independently recomputed internal RCWA currents',
            'final_cases':final,'all_cases':records,'AB_current_differences':pairs,
            'reference_convergence':reference_convergence,'source_checks':source_checks,
            'unfiltered_material_comparisons':{k:v['physical_comparisons'] for k,v in bank.items()},
            'unfiltered_material_reference_convergence':{k:v['physical_convergence'] for k,v in bank.items()},
            'new_FEM_solves':0,'new_VIE_solves':0,'production_authorized':False,
            'working_current_target':.01,'working_reference_budget':.001,
            **verdict,
            'acceptance_note':'User requested measured errors, not a new formal current tolerance;1%/0.1% are explicitly labeled working targets.'})
    except Exception:
        import traceback
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'new_FEM_solves':0});raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prototype');parser.add_argument('--reference-harmonics',nargs='+',type=int,default=[321,401,501])
    parser.add_argument('--_worker');args=parser.parse_args()
    if args._worker:worker(args._worker);return
    if not args.prototype:parser.error('--prototype required')
    levels=sorted(set(args.reference_harmonics))
    if len(levels)<2 or any(n<241 or n>501 or n%2!=1 for n in levels):parser.error('At least2 odd total harmonics241..501 required')
    root=Path(__file__).resolve().parents[1];out=new_run(root/'results','internal_current_validation')
    write_json(out/'request.json',{'prototype':str(Path(args.prototype).resolve()),'reference_harmonics':levels,
        'output':str(out),'cases':CASES,'new_FEM_solves':0});print(out,flush=True)
    samples=[];aborted=None
    with (out/'console.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(out/'request.json')],stdout=log,stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        started=time.monotonic()
        try:
            while proc.poll() is None:
                rss=0
                try:
                    for child in [psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True):
                        try:rss+=child.memory_info().rss
                        except psutil.Error:pass
                except psutil.Error:pass
                available=psutil.virtual_memory().available;samples.append([time.monotonic()-started,rss,available])
                if rss>2e9 or available<1.5e9 or time.monotonic()-started>1200:aborted='resource_or_time_limit';break
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                try:
                    for child in reversed(psutil.Process(proc.pid).children(recursive=True)):
                        try:child.kill()
                        except psutil.Error:pass
                    proc.kill()
                except psutil.Error:pass
            proc.wait()
    np.savetxt(out/'resources.csv',samples,delimiter=',',header='seconds,rss_bytes,available_bytes')
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted,'new_FEM_solves':0})
    if proc.returncode or aborted:raise RuntimeError(f'Preserved failure: {out/"console.log"}')


if __name__=='__main__':main()
