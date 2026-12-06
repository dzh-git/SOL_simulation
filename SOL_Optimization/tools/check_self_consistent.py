"""Input-only self-consistent TE/TM prototype, independently checked by RCWA.

Predictions for A/B and two predeclared held-out codes are frozen before any
reference computation. Never starts COMSOL or signs production acceptance.
"""
from pathlib import Path
import argparse
import gc
import json
import os
import subprocess
import sys
import time
# Bound this independent Python process rather than changing the user's environment.
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import write_json
from solopt.comsol_backend.worker import new_run
from solopt.response_database.store import file_hash
from solopt.coupling.self_consistent import SelfConsistentStrip

PATTERNS=['01000111110000010','10110111110001101','10101010101010101','00110100101101010']


def stage_acceptance(metrics,power_errors,balance,reference_metrics):
    keys=('E_relative_L2','H_relative_L2','nonzero_E_relative_L2','nonzero_H_relative_L2')
    def below(rows,tolerance):
        return bool(rows) and all(row.get(k) is not None and np.isfinite(row[k]) and 0<=row[k]<=tolerance
                                  for row in rows for k in keys)
    checks={'full_and_nonzero_fields_1percent':below(metrics,.01),
            'reference_RCWA241_to321_0p1percent':below(reference_metrics,.001),
            'R_T_absolute_errors_over_Pin':all(k in power_errors and np.isfinite(power_errors[k]) and abs(power_errors[k])<=.005 for k in ('R','T')),
            'closed_balance_over_Pin':bool(np.isfinite(balance) and abs(balance)<=.005)}
    return {'passed':bool(all(checks.values())),'checks':checks}


def errors(e,h,er,hr):
    def relative(a,b):
        scale=float(np.linalg.norm(b))
        return float(np.linalg.norm(a-b)/scale) if scale>1e-14 else None
    result={'E_relative_L2':relative(e,er),'H_relative_L2':relative(h,hr)}
    # Report nonzero spectra separately so a strong zero order cannot hide scattering error.
    ep,hp,rp,rh=[np.fft.fft(a,axis=-1)/a.shape[-1] for a in (e,h,er,hr)]
    result['nonzero_E_relative_L2']=relative(ep[...,1:],rp[...,1:])
    result['nonzero_H_relative_L2']=relative(hp[...,1:],rh[...,1:])
    return result


def worker(request_path):
    r=json.loads(Path(request_path).read_text(encoding='utf8'));out=Path(r['output'])
    records=[];prediction_hashes={};source_task=r['source_task']
    try:
        # Independent predictions first. RCWA is not imported until they are all saved.
        for pol in r['polarizations']:
            for code in r['patterns']:
                task=dict(source_task,pattern=code)
                for n,nz in r['levels']:
                    name=f'{pol}_{code}_N{n}_Z{nz}';folder=out/name;folder.mkdir()
                    write_json(folder/'inputs.json',{'task':task,'harmonics':n,'z_cells':nz,
                        'reference_fields_used':False,'prediction_source':'Independent self-consistent VIE'})
                    solver=SelfConsistentStrip.from_task(task,pol,harmonics=n,z_cells=nz)
                    x=(np.arange(512)+.5)*solver.period_m/512-solver.period_m/2
                    zs=np.array([-100.,-175.,225.,350.])*1e-9
                    field=[solver.fields(x,z) for z in zs]
                    path=folder/'prediction.npz'
                    np.savez_compressed(path,x_m=x,z_m=zs,E=np.array([v[0] for v in field]),
                        H=np.array([v[1] for v in field]),orders=solver.orders,
                        polarization_coefficients=solver.polarization_coefficients,
                        current_density_coefficients_A_per_m2=solver.current_density_coefficients,
                        polarization_component_names=['y'] if pol=='TE' else ['x','z'],
                        internal_E_coefficients=solver.internal_E_coefficients,z_cells_m=solver.z_m,
                        reflected_E_at_height=solver.reflected,transmitted_E_at_zero=solver.transmitted,
                        metadata_json=json.dumps({'source':'Independent input-only volume integral equation; NOT COMSOL/RCWA',
                            'current_definition':'P=(eps-eps_air)E; J=+i omega epsilon0 P; TM uses Li normal-D rule',
                            'basis':'physical Cartesian x,y,z','time':'exp(+i omega t)'}))
                    record={'name':name,'pattern':code,'polarization':pol,'harmonics':n,'z_cells':nz,
                            'period_m':solver.period_m,'solve_info':solver.solve_info,'power':solver.power}
                    records.append(record);write_json(folder/'prediction_info.json',record)
                    prediction_hashes[str(path.relative_to(out))]=file_hash(path)
                    write_json(out/'predictions.json',records)
                    print(f"predicted {name}: iterations={solver.solve_info['iterations']} residual={solver.solve_info['relative_residual']:.3g}",flush=True)
                    del solver;gc.collect()
        write_json(out/'frozen_predictions.json',{'sha256':prediction_hashes,
            'reference_imported_during_prediction':False,'patterns_predeclared':r['patterns']})
        from solopt.coupling.rcwa1d import RCWA1D
        references={};comparisons=[]
        for pol in r['polarizations']:
            for code in r['patterns']:
                task=dict(source_task,pattern=code)
                refdir=out/f'reference_{pol}_{code}';refdir.mkdir()
                models={n:RCWA1D.from_task(task,pol,n) for n in (241,321)}
                sample=next(v for v in records if v['pattern']==code and v['polarization']==pol)
                with np.load(out/sample['name']/'prediction.npz') as a:x=np.array(a['x_m']);zs=np.array(a['z_m'])
                fields={n:[m.fields(x,z) for z in zs] for n,m in models.items()}
                ref_convergence=[errors(*fields[241][i],*fields[321][i]) for i in range(len(zs))]
                references[pol+'_'+code]={'RCWA241_to321':ref_convergence,'power':models[321].power}
                np.savez_compressed(refdir/'fields.npz',x_m=x,z_m=zs,
                    RCWA241_E=[v[0] for v in fields[241]],RCWA241_H=[v[1] for v in fields[241]],
                    RCWA321_E=[v[0] for v in fields[321]],RCWA321_H=[v[1] for v in fields[321]],
                    metadata_json='Independent RCWA validation ONLY; never supplied to VIE solver')
                for row in [v for v in records if v['pattern']==code and v['polarization']==pol]:
                    path=out/row['name']/'prediction.npz'
                    if file_hash(path)!=prediction_hashes[str(path.relative_to(out))]:raise ValueError('Frozen prediction changed during validation')
                    with np.load(path) as a:
                        metrics=[errors(a['E'][i],a['H'][i],*fields[321][i]) for i in range(len(zs))]
                    powers={k:row['power'][k]-models[321].power[k] for k in ('R','T')}
                    # Prototype1% is separate from unchanged COMSOL0.5% source/field gate.
                    acceptance=stage_acceptance(metrics,powers,row['power']['closed_balance'],ref_convergence)
                    comp={'name':row['name'],'pattern':code,'polarization':pol,'harmonics':row['harmonics'],
                        'z_cells':row['z_cells'],'planes':[{'z_m':float(z),'metrics':m} for z,m in zip(zs,metrics)],
                        'power_absolute_errors_over_Pin':powers,'prototype_stage_passed':acceptance['passed'],
                        'acceptance':acceptance}
                    comparisons.append(comp);write_json(out/row['name']/'comparison.json',comp)
        finest=max(r['levels'],key=lambda x:(x[0],x[1]))
        final=[v for v in comparisons if [v['harmonics'],v['z_cells']]==finest]
        convergence=[]
        for pol in r['polarizations']:
            for code in r['patterns']:
                ordered=[row for row in records if row['polarization']==pol and row['pattern']==code]
                for left,right in zip(ordered,ordered[1:]):
                    with np.load(out/left['name']/'prediction.npz') as a,np.load(out/right['name']/'prediction.npz') as b:
                        metric=[errors(a['E'][i],a['H'][i],b['E'][i],b['H'][i]) for i in range(len(zs))]
                    convergence.append({'polarization':pol,'pattern':code,
                        'levels':[[left['harmonics'],left['z_cells']],[right['harmonics'],right['z_cells']]],'planes':metric})
        convergence_checks=[]
        for pol in r['polarizations']:
            for code in r['patterns']:
                rows=[v for v in convergence if v['polarization']==pol and v['pattern']==code]
                harmonic=[v for v in rows if v['levels'][0][1]==v['levels'][1][1]]
                axial=[v for v in rows if v['levels'][0][0]==v['levels'][1][0]]
                def last_change(values):
                    return max(v for m in values[-1]['planes'] for v in m.values()) if values and all(v is not None for m in values[-1]['planes'] for v in m.values()) else None
                h,z=last_change(harmonic),last_change(axial)
                convergence_checks.append({'polarization':pol,'pattern':code,'last_harmonic_change':h,
                    'last_axial_change':z,'tolerance':.005,'passed':bool(h is not None and z is not None and max(h,z)<=.005)})
        write_json(out/'summary.json',{'prototype_source':'Independent globally self-consistent polarization VIE',
            'reference_source':'Separate RCWA241/321 computation, after all predictions frozen',
            'comparisons':comparisons,'final_level':finest,'final_comparisons':final,'convergence':convergence,
            'reference_convergence':references,'prediction_count':len(records),'new_COMSOL_solves':0,
            'field_tolerance':.01,'reference_convergence_tolerance':.001,'self_convergence':convergence_checks,
            'power_absolute_tolerance_over_Pin':.005,
            'prototype_stage_passed':bool(all(v['prototype_stage_passed'] for v in final) and all(v['passed'] for v in convergence_checks)),
            'production_authorized':False,'scope':'Only measured lossless1D strips; no radial3D,160um or350um focus validation'})
    except Exception:
        import traceback
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'production_authorized':False})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task');parser.add_argument('--polarization',choices=['TE','TM','both'],default='both')
    parser.add_argument('--levels',nargs='+',default=['81:64','161:64','241:64','241:128'])
    parser.add_argument('--_worker');args=parser.parse_args()
    if args._worker:worker(args._worker);return
    if not args.task:parser.error('--task required')
    source=Path(args.task).resolve();task=json.loads(source.read_text(encoding='utf8'))
    if task['pattern']!=PATTERNS[0]:parser.error('Use original17-bit A task; held-outs are fixed before prediction')
    levels=[list(map(int,v.split(':'))) for v in args.levels]
    if len(levels)>4 or any(len(v)!=2 or v[0]%2!=1 or not 1<=v[0]<=241 or not 8<=v[1]<=128 for v in levels):
        parser.error('At most4 levels; odd harmonics<=241, z cells8..128')
    if len({tuple(v) for v in levels})!=len(levels):parser.error('Distinct levels required')
    for a,b in zip(levels,levels[1:]):
        if b[0]<a[0] or b[1]<a[1] or (b[0]!=a[0] and b[1]!=a[1]):
            parser.error('Increase one discretization parameter at a time; keep the other fixed')
    # Validate an input-only geometry without starting a solve.
    cfg=task['config'];dr=cfg['geometry']['cell_width_nm']*1e-9
    width=max(17,cfg['comsol']['supercell_cells'])*dr+2*cfg['comsol']['guard_nm']*1e-9
    if width>3e-6 or cfg['geometry']['ring_height_nm']>300:parser.error('Local prototype width<=3um,height<=300nm')
    root=Path(__file__).resolve().parents[1];out=new_run(root/'results','self_consistent_validation')
    request={'source_task':task,'source_task_sha256':file_hash(source),'patterns':PATTERNS,
        'levels':levels,'polarizations':['TE','TM'] if args.polarization=='both' else [args.polarization],
        'output':str(out),'new_COMSOL_solves':0,'production_authorized':False}
    write_json(out/'request.json',request);print(out,flush=True)
    samples=[];aborted=None
    with (out/'console.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(out/'request.json')],
            stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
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
                if rss>2e9 or available<1.5e9 or time.monotonic()-started>1200:
                    aborted='resource_or_time_limit';break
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
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted,'new_COMSOL_solves':0})
    if proc.returncode or aborted:raise RuntimeError(f'Preserved failure: {out/"console.log"}')


if __name__=='__main__':main()
