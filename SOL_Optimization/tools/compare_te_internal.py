"""Saved COMSOL TE interior versus same-geometry RCWA/VIE; no new FEM solve."""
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
from solopt.configuration import write_json
from solopt.comsol_backend.worker import new_run
from solopt.response_database.store import file_hash
from solopt.coupling.self_consistent import SelfConsistentStrip
from solopt.coupling.rcwa1d import RCWA1D
from solopt.coupling.current_validation import (project_fem_polarization,current_errors,
    physical_polarization,rcwa_projected_polarization,rcwa_cell_averages,interval_matrix,vie_te_implied_cell_fields)


def worker(request_path):
    r=json.loads(Path(request_path).read_text(encoding='utf8'));out=Path(r['output']);source=Path(r['extraction'])
    task_path=Path(r['task']);task=json.loads(task_path.read_text(encoding='utf8'))
    audit=json.loads((source/'extraction.json').read_text(encoding='utf8'))
    if file_hash(task_path)!=audit['source_hashes']['task.json'] or not audit['original_model_unchanged']:
        raise ValueError('Extraction/task/source integrity mismatch')
    cfg=task['config'];p=cfg['physics'];h=cfg['geometry']['ring_height_nm']*1e-9
    if task['pattern']!='010' or cfg['geometry']['cell_width_nm']!=50.:
        raise ValueError('Use saved50nm-strip TE evidence')
    scale=abs((p['ring_n']**2-p['incident_n']**2)*p['amplitude_V_per_m'])
    factor=1j*2*np.pi*c/(p['wavelength_nm']*1e-9)*epsilon_0
    grids={};files={}
    for row in audit['grids']:
        path=source/row['file']
        if file_hash(path)!=row['sha256']:raise ValueError('Extraction array hash mismatch')
        with np.load(path,allow_pickle=False) as a:grids[row['setting']]={k:np.array(a[k]) for k in a.files}
        files[row['setting']]={'file':str(path),'sha256':row['sha256']}
    edges=grids['fine']['z_edges_m'];nz=len(edges)-1
    solver=SelfConsistentStrip.from_task(task,'TE',harmonics=241,z_cells=nz)
    period=solver.period_m;orders=solver.orders
    if not np.allclose(edges,np.linspace(0,h,nz+1),rtol=0,atol=1e-18):raise ValueError('Axial cell mismatch')
    vie=physical_polarization(solver.polarization_coefficients)
    fem={k:project_fem_polarization(v,orders,period,p['ring_n']**2-p['incident_n']**2) for k,v in grids.items()}
    fem_e={k:project_fem_polarization(v,orders,period,1.) for k,v in grids.items()}
    fem_h={k:project_fem_polarization(dict(v,COMSOL_E=v['COMSOL_H']),orders,period,1.) for k,v in grids.items()}
    vie_e,vie_h=vie_te_implied_cell_fields(solver,edges)
    material_mask=interval_matrix(orders,orders,period,solver.segments)
    vie_e=np.einsum('mn,cnz->cmz',material_mask,vie_e);vie_h=np.einsum('mn,cnz->cmz',material_mask,vie_h)
    e_scale=abs(p['amplitude_V_per_m']);h_scale=p['incident_n']*e_scale/solver.Z0
    np.savez_compressed(out/'aligned_VIE_FEM_currents.npz',orders=orders,z_edges_m=edges,
        VIE_J=factor*vie,COMSOL_coarse_J=factor*fem['coarse'],COMSOL_fine_J=factor*fem['fine'],
        VIE_internal_E_coefficients=solver.internal_E_coefficients,
        COMSOL_regional_E=fem_e['fine'],COMSOL_regional_H=fem_h['fine'],
        VIE_implied_cell_average_regional_E=vie_e,VIE_implied_cell_average_regional_H=vie_h,
        metadata_json=json.dumps({'COMSOL':'Read-only saved actual TE fields, material current integrated then projected',
                'VIE':'New input-only same-geometry Python solve; no FEM solve','P_to_J':'i omega epsilon0',
                'VIE_E_H_definition':'Analytic cell averages of Green fields implied by piecewise-constant Py; distinct from stored collocation E and raw current unknowns'}))
    references={};rows=[];changes=[];previous=None
    for n in (321,401,501):
        reference=RCWA1D.from_task(task,'TE',n)
        ref=rcwa_projected_polarization(reference,orders,edges)
        e,hfield=rcwa_cell_averages(reference,edges)
        mask=interval_matrix(orders,reference.orders,period,reference.segments)
        field_e=np.einsum('mn,cnz->cmz',mask,e);field_h=np.einsum('mn,cnz->cmz',mask,hfield)
        references[n]=ref
        row={'reference_harmonics':n,
            'FEM_vs_RCWA':current_errors(fem['fine'],ref,edges,scale),
            'VIE_vs_RCWA':current_errors(vie,ref,edges,scale),
            'FEM_vs_RCWA_E':current_errors(fem_e['fine'],field_e,edges,e_scale),
            'FEM_vs_RCWA_H':current_errors(fem_h['fine'],field_h,edges,h_scale),
            'VIE_implied_vs_RCWA_E':current_errors(vie_e,field_e,edges,e_scale),
            'VIE_implied_vs_RCWA_H':current_errors(vie_h,field_h,edges,h_scale)}
        rows.append(row)
        if previous is not None:changes.append({'harmonics':[previous[0],n],'current':current_errors(previous[1],ref,edges,scale),
            'E':current_errors(previous[2],field_e,edges,e_scale),'H':current_errors(previous[3],field_h,edges,h_scale)})
        np.savez_compressed(out/f'RCWA{n}_aligned.npz',orders=orders,z_edges_m=edges,RCWA_J=factor*ref,
                            RCWA_regional_E=field_e,RCWA_regional_H=field_h,
                            metadata_json='Independent RCWA internal material currents/fields, NOT COMSOL')
        previous=(n,ref,field_e,field_h);print(f'RCWA{n}: FEM current {row["FEM_vs_RCWA"]["relative_L2"]:.6g}, VIE current {row["VIE_vs_RCWA"]["relative_L2"]:.6g}',flush=True)
        del reference;gc.collect()
    write_json(out/'summary.json',{'source':'Actual saved COMSOL TE interior versus independent RCWA and input-only VIE',
        'geometry':'200nm period,50nm center strip,150nm relief,405nm losslessGaN',
        'input_files':files,'original_model_sha256':audit['source_model_sha256_before'],
        'original_model_unchanged':audit['original_model_unchanged'],'source_power_audit':audit['source_power_audit'],
        'FEM_quadrature_change':current_errors(fem['coarse'],fem['fine'],edges,scale),
        'FEM_E_quadrature_change':current_errors(fem_e['coarse'],fem_e['fine'],edges,e_scale),
        'FEM_H_quadrature_change':current_errors(fem_h['coarse'],fem_h['fine'],edges,h_scale),
        'VIE_vs_FEM':current_errors(vie,fem['fine'],edges,scale),'comparisons':rows,
        'VIE_implied_vs_FEM_E':current_errors(vie_e,fem_e['fine'],edges,e_scale),
        'VIE_implied_vs_FEM_H':current_errors(vie_h,fem_h['fine'],edges,h_scale),
        'RCWA_current_reference_convergence':changes,'VIE_solve_info':solver.solve_info,'VIE_power':solver.power,
        'new_FEM_solves':0,'new_VIE_solves':1,'production_authorized':False,
        'projection':'True material current first, then241-order band and128axial-cell averages',
        'working_current_target':.01,'working_reference_budget':.001,
        'internal_current_working_target_passed':bool(max(rows[-1][k]['relative_L2'] for k in ('FEM_vs_RCWA','VIE_vs_RCWA'))<=.01
            and current_errors(vie,fem['fine'],edges,scale)['relative_L2']<=.01
            and changes[-1]['current']['relative_L2']<=.001
            and current_errors(fem['coarse'],fem['fine'],edges,scale)['relative_L2']<=.001)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extraction');parser.add_argument('--task');parser.add_argument('--_worker');a=parser.parse_args()
    if a._worker:worker(a._worker);return
    if not a.extraction or not a.task:parser.error('--extraction and --task required')
    root=Path(__file__).resolve().parents[1];out=new_run(root/'results','te_internal_comparison')
    request={'extraction':str(Path(a.extraction).resolve()),'task':str(Path(a.task).resolve()),'output':str(out),'new_FEM_solves':0}
    write_json(out/'request.json',request);print(out,flush=True)
    rows=[];aborted=None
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
                available=psutil.virtual_memory().available;rows.append([time.monotonic()-started,rss,available])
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
    np.savetxt(out/'resources.csv',rows,delimiter=',',header='seconds,rss_bytes,available_bytes')
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted,'new_FEM_solves':0})
    if proc.returncode or aborted:raise RuntimeError(f'Preserved failure: {out/"console.log"}')


if __name__=='__main__':main()
