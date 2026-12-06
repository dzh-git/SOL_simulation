"""Frozen-code dense/recursive same-grid comparison with real process sampling."""
from pathlib import Path
import argparse,json,os,sys,time,subprocess,shutil
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'


def worker(path):
    r=json.loads(Path(path).read_text());sys.path.insert(0,r['snapshot'])
    import numpy as np
    from solopt.coupling.grid_vie import GridVIE,require_lossless_physics
    from solopt.objectives.power import disk_powers
    from solopt.configuration import write_json
    root=Path(__file__).resolve().parents[1];sys.path.append(str(root))
    from tools.check_grid_vie_outputs import material_grid
    cfg=r['config'];p=cfg['physics'];si=cfg['si'];started=time.perf_counter()
    require_lossless_physics(p)
    solver=GridVIE(period_m=si['period_m'],wavelength_m=si['wavelength_m'],height_m=si['height_m'],
        incident_index=p['incident_n'],substrate_index=p['substrate_n'],relief_index=p['ring_n'],
        material_fraction=material_grid(cfg,r['pattern'],r['n']),z_cells=r['nz'],amplitude=p['amplitude_V_per_m'],
        axial_kernel=r['kernel'],max_iterations=r.get('max_iterations',900),**r.get('options',{}))
    spectrum=solver.outgoing_substrate(si['extraction_depth_m']);half=cfg['propagation']['target_half_width_nm']*1e-9
    x=(np.arange(128)+.5)*2*half/128-half;e,h=spectrum.fields_at(si['focal_depth_m'],x,x)
    out=Path(r['output'])
    np.savez_compressed(out/'prediction.npz',P=solver.P,qx=spectrum.qx,qy=spectrum.qy,E_orders=spectrum.E,H_orders=spectrum.H,
        x_m=x,E=e,H=h,source_depth_m=spectrum.source_depth_m,target_depth_m=si['focal_depth_m'])
    write_json(out/'summary.json',{'solve_info':solver.solve_info,'power':solver.power,
        'disk_metrics':disk_powers(e,h,x,x,si['disk_radii_m'],solver.power['incident_power_W']),
        'total_compute_seconds':time.perf_counter()-started,'mean_iteration_wall_seconds':solver.solve_info['seconds']/max(solver.solve_info['iterations'],1),
        'new_FEM_solves':0,'source':'IndependentPython; frozen dense/recursive comparison'})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--_worker');a=parser.parse_args()
    if a._worker:worker(a._worker);return
    import psutil,numpy as np
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
    from solopt.comsol_backend.worker import new_run
    from solopt.configuration import load_config,write_json
    from solopt.propagation.observables import compare_outputs,complex_field_error
    from solopt.response_database.store import file_hash
    out=new_run(root/'results','recursive_equivalence');print(out,flush=True)
    snapshot=out/'code_snapshot';shutil.copytree(root/'solopt',snapshot/'solopt',ignore=shutil.ignore_patterns('__pycache__'))
    write_json(out/'source_hashes.json',{str(p.relative_to(snapshot)):file_hash(p)for p in snapshot.rglob('*.py')})
    cases={'disk':(load_config(root/'configs/output_disk_200nm.json'),'100',48,32),
        'A':(load_config(root/'configs/output_radial_2p3um.json'),'01000111110000010',96,24),
        'B':(load_config(root/'configs/output_radial_2p3um.json'),'10110111110001101',96,24)}
    rows=[]
    for name,(cfg,pattern,n,nz)in cases.items():
        for kernel in ('dense','recursive'):
            folder=out/(name+'_'+kernel);folder.mkdir()
            request={'snapshot':str(snapshot),'config':cfg,'pattern':pattern,'n':n,'nz':nz,'kernel':kernel,'output':str(folder)}
            write_json(folder/'request.json',request);samples=[];aborted=None;started=time.monotonic()
            with (folder/'console.log').open('w',encoding='utf8')as log:
                proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(folder/'request.json')],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                while proc.poll()is None:
                    try:rss=psutil.Process(proc.pid).memory_info().rss
                    except psutil.Error:rss=0
                    available=psutil.virtual_memory().available;samples.append([time.monotonic()-started,rss,available])
                    if rss>5.5e9 or available<1.5e9 or time.monotonic()-started>1800:
                        aborted='resource_or_time_guard';proc.kill();break
                    time.sleep(.1)
                proc.wait()
            np.savetxt(folder/'resources.csv',samples,delimiter=',',header='seconds,rss_bytes,available_bytes')
            execution={'exit_code':proc.returncode,'aborted':aborted,'wall_seconds':time.monotonic()-started,
                'sampled_peak_rss_bytes':max(v[1]for v in samples),'min_available_bytes':min(v[2]for v in samples),'new_FEM_solves':0}
            write_json(folder/'execution.json',execution)
            if proc.returncode or aborted:raise RuntimeError('Preserved benchmark failure '+str(folder))
            print(name,kernel,execution['wall_seconds'],execution['sampled_peak_rss_bytes'],flush=True)
        with np.load(out/(name+'_dense')/'prediction.npz')as f:ref={k:f[k]for k in f.files}
        with np.load(out/(name+'_recursive')/'prediction.npz')as f:pred={k:f[k]for k in f.files}
        pin=json.loads((out/(name+'_dense')/'summary.json').read_text())['power']['incident_power_W']
        rows.append({'case':name,'outgoing_fields':complex_field_error(pred['E_orders'],pred['H_orders'],ref['E_orders'],ref['H_orders']),
            'design_plane':compare_outputs(pred['E'],pred['H'],ref['E'],ref['H'],ref['x_m'],ref['x_m'],cfg['si']['disk_radii_m'],pin),
            'dense_summary':json.loads((out/(name+'_dense')/'summary.json').read_text()),
            'recursive_summary':json.loads((out/(name+'_recursive')/'summary.json').read_text()),
            'dense_execution':json.loads((out/(name+'_dense')/'execution.json').read_text()),
            'recursive_execution':json.loads((out/(name+'_recursive')/'execution.json').read_text())})
        write_json(out/'summary.json',{'cases':rows,'new_FEM_solves':0,'scope':'Same-grid operator equivalence only; not full160um validation'})


if __name__=='__main__':main()
