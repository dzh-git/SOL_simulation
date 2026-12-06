"""Serial frozen-code projected-vs-expanded/restart/warm-start campaign;0FEM."""
from pathlib import Path
import argparse,json,os,sys,time,subprocess,shutil
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import psutil


def worker(path):
    request=json.loads(Path(path).read_text(encoding='utf8'));sys.path.insert(0,request['snapshot'])
    from solopt.coupling.grid_vie import GridVIE,require_lossless_physics
    from solopt.coupling.grid_memory import sample_material
    from solopt.coupling.current_space import CurrentSpace
    from solopt.coupling.current_state import save_state,load_initial_state
    from solopt.objectives.power import disk_powers
    from solopt.configuration import write_json
    from solopt.response_database.store import file_hash
    cfg=request['config'];p=cfg['physics'];si=cfg['si'];options=request['options'];folder=Path(request['output'])
    require_lossless_physics(p);started=time.perf_counter()
    material=sample_material(cfg,request['pattern'],request['n']);initial=None
    if request.get('initial_state'):
        state=Path(request['initial_state'])
        if file_hash(state)!=request['initial_state_sha256']:raise ValueError('Initial state changed')
        space=CurrentSpace(material,request['nz'],material_only=True,mirror=True,basis_size=8,polarization_axis=p['polarization'])
        initial=load_initial_state(state,cfg,request['pattern'],space,'symmetric')
    solver=GridVIE(period_m=si['period_m'],wavelength_m=si['wavelength_m'],height_m=si['height_m'],
        incident_index=p['incident_n'],substrate_index=p['substrate_n'],relief_index=p['ring_n'],
        material_fraction=material,z_cells=request['nz'],amplitude=p['amplitude_V_per_m'],polarization_axis=p['polarization'],
        max_iterations=1800,material_only=True,mirror=True,basis_size=8,nyquist_policy='symmetric',
        initial_coefficients=initial,**options)
    spectrum=solver.outgoing_substrate(si['extraction_depth_m']);half=cfg['propagation']['target_half_width_nm']*1e-9
    x=(np.arange(128)+.5)*2*half/128-half;e,h=spectrum.fields_at(si['focal_depth_m'],x,x)
    np.savez_compressed(folder/'prediction.npz',qx=spectrum.qx,qy=spectrum.qy,E_orders=spectrum.E,H_orders=spectrum.H,
        x_m=x,E=e,H=h,source_depth_m=spectrum.source_depth_m,target_depth_m=si['focal_depth_m'])
    if options['execution']=='projected':save_state(folder/'current_coefficients.npz',solver.coefficients,solver.space,cfg,request['pattern'],'symmetric')
    write_json(folder/'summary.json',{'solve_info':solver.solve_info,'power':solver.power,
        'disk_metrics':disk_powers(e,h,x,x,si['disk_radii_m'],solver.power['incident_power_W']),
        'total_compute_seconds':time.perf_counter()-started,'initial_guess_used':initial is not None,
        'new_FEM_solves':0,'source':'Python VIE; no FEM/reference fields in equation'})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--_worker')
    parser.add_argument('--reference',default='results/compressed_vie_20261206_153948_bcca1c7a')
    parser.add_argument('--skip-large',action='store_true');a=parser.parse_args()
    if a._worker:worker(a._worker);return
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
    from solopt.configuration import write_json
    from solopt.comsol_backend.worker import new_run
    from solopt.response_database.store import file_hash
    from solopt.propagation.observables import complex_field_error,compare_outputs
    reference=Path(a.reference).resolve();out=new_run(root/'results','projected_vie');print(out,flush=True)
    snapshot=out/'code_snapshot';shutil.copytree(root/'solopt',snapshot/'solopt',ignore=shutil.ignore_patterns('__pycache__'))
    write_json(out/'source_hashes.json',{str(p.relative_to(snapshot)):file_hash(p)for p in snapshot.rglob('*.py')})
    shutil.copy2(__file__,out/'campaign_source.py')
    summary={'cases':{},'comparisons':{},'reference_directory':str(reference),'new_FEM_solves':0,
        'full160um_SOL_validated':False,'production_authorized':False}
    def run(name,source,n=None,execution='projected',restart=30,pre=None,initial=None):
        prior=json.loads((source/'request.json').read_text(encoding='utf8'));cfg=prior['config']
        pattern=prior['pattern'];cfg['geometry']['binary_pattern']=pattern
        options={'execution':execution,'gmres_restart':restart,'preconditioner':pre or prior['options']['preconditioner']}
        folder=out/name;folder.mkdir();request={'snapshot':str(snapshot),'config':cfg,'pattern':pattern,
            'n':n or prior['n'],'nz':prior['nz'],'options':options,'output':str(folder)}
        if initial:
            request.update(initial_state=str(initial.resolve()),initial_state_sha256=file_hash(initial))
        write_json(folder/'request.json',request)
        started=time.monotonic();samples=[];reason=None
        with(folder/'console.log').open('w',encoding='utf8')as log:
            proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(folder/'request.json')],
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            while proc.poll()is None:
                try:
                    p=psutil.Process(proc.pid);rss=sum(v.memory_info().rss for v in[p]+p.children(recursive=True)if v.is_running())
                except psutil.Error:rss=0
                free=psutil.virtual_memory().available;elapsed=time.monotonic()-started;samples.append([elapsed,rss,free])
                if rss>5.5e9:reason='rss_budget_5p5GB'
                elif free<1.5e9:reason='system_free_below_1p5GB'
                elif elapsed>900:reason='wall_time_limit_900s'
                if reason:proc.kill();break
                time.sleep(.1)
            proc.wait()
        np.savetxt(folder/'resources.csv',samples,delimiter=',',header='seconds,rss_bytes,available_bytes')
        execution_record={'exit_code':proc.returncode,'aborted':reason,'wall_seconds':time.monotonic()-started,
            'sampled_peak_rss_bytes':max(v[1]for v in samples),'min_available_bytes':min(v[2]for v in samples),
            'rss_scope':'worker plus all descendants, sampled0.1s'}
        write_json(folder/'execution.json',execution_record)
        row={'directory':name,'execution':execution_record,'request':request};summary['cases'][name]=row
        if proc.returncode==0 and reason is None:row['summary']=json.loads((folder/'summary.json').read_text())
        write_json(out/'summary.json',summary)
        print(name,execution_record['wall_seconds'],execution_record['sampled_peak_rss_bytes'],
            row.get('summary',{}).get('solve_info',{}).get('iterations',reason or'FAILED'),flush=True)
        return folder if'summary'in row else None
    def compare(label,prediction,ref):
        with np.load(prediction/'prediction.npz')as f:pred={k:f[k]for k in f.files}
        with np.load(ref/'prediction.npz')as f:actual={k:f[k]for k in f.files}
        sr=json.loads((ref/'summary.json').read_text());pin=sr['power']['incident_power_W']
        req=json.loads((prediction/'request.json').read_text());radii=req['config']['si']['disk_radii_m']
        summary['comparisons'][label]={'outgoing':complex_field_error(pred['E_orders'],pred['H_orders'],actual['E_orders'],actual['H_orders']),
            'design_plane':compare_outputs(pred['E'],pred['H'],actual['E'],actual['H'],actual['x_m'],actual['x_m'],radii,pin)}
        write_json(out/'summary.json',summary)
        return summary['comparisons'][label]
    for code in'ABC':
        source=reference/(code+'_basis8');result=run(code+'96_equivalence',source)
        if result is None:raise RuntimeError('Same-grid projected solve failed; retained evidence')
        compare(code+'96_vs_saved8',result,source)
    control=run('A128_expanded_control',reference/'A_128',execution='expanded',pre='diagonal')
    if control is None:raise RuntimeError('Fresh expanded control failed')
    timings={}
    for restart in(10,20,30):
        name='A128_restart'+str(restart);result=run(name,reference/'A_128',restart=restart,pre='diagonal')
        if result:
            metrics=compare(name,result,control)
            if metrics['outgoing']['raw_relative_L2']<1e-4 and metrics['design_plane']['power_density_relative_L2']<1e-4:
                timings[restart]=summary['cases'][name]['execution']['wall_seconds']
    if not timings:raise RuntimeError('No reliable projected restart completed')
    selected=min(timings,key=timings.get);summary['selected_restart']=selected
    warm=run('A128_warm96',reference/'A_128',restart=selected,pre='diagonal',initial=out/'A96_equivalence/current_coefficients.npz')
    if warm:compare('A128_warm_vs_control',warm,control)
    b=run('B128_selected',reference/'B_128',restart=selected,pre='diagonal')
    if b:compare('B128_vs_saved',b,reference/'B_128')
    ratio=summary['cases']['A128_expanded_control']['execution']['wall_seconds']/timings.get(30,float('inf'))
    summary['A128_same_restart_measured_speedup']=ratio
    summary['large_attempt_eligible']=bool(ratio>1.05)
    write_json(out/'summary.json',summary)
    if summary['large_attempt_eligible']and not a.skip_large:
        large=reference/'A_4p6_192'
        coarse=run('A4p6_192',large,restart=30,pre='diagonal')
        if coarse:
            compare('A4p6_192_vs_saved',coarse,large)
            fine=run('A4p6_256_warm192',large,n=256,restart=30,pre='diagonal',initial=coarse/'current_coefficients.npz')
            if fine:compare('A4p6_192_to256',coarse,fine)
    write_json(out/'summary.json',summary)


if __name__=='__main__':main()
