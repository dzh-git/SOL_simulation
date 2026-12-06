"""Input-only bounded3D Python evaluator; explicit cost preflight for large cells."""
from pathlib import Path
import argparse,json,os,sys,time
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import load_config,write_json
from solopt.comsol_backend.worker import new_run
from solopt.geometry.coding import cell_count
from solopt.initialization.fresnel import fresnel_pattern
from solopt.coupling.grid_vie import GridVIE,require_lossless_physics
from solopt.objectives.power import downward_poynting,disk_powers
from tools.check_grid_vie_outputs import material_grid
from solopt.coupling.current_space import CurrentSpace
from solopt.coupling.current_state import save_state,load_initial_state
from solopt.coupling.grid_memory import memory_preflight
from solopt.response_database.store import file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True)
    parser.add_argument('--pattern');parser.add_argument('--grid-xy',type=int,default=48)
    parser.add_argument('--z-cells',type=int,default=32);parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--max-iterations',type=int,default=300)
    parser.add_argument('--axial-kernel',choices=['dense','recursive'],default='recursive')
    parser.add_argument('--material-only',action='store_true');parser.add_argument('--mirror',action='store_true')
    parser.add_argument('--basis-size',type=int);parser.add_argument('--gmres-restart',type=int,default=30)
    parser.add_argument('--nyquist-policy',choices=['legacy','symmetric'],default='legacy')
    parser.add_argument('--preconditioner',choices=['diagonal','column'],default='diagonal')
    parser.add_argument('--execution',choices=['expanded','projected'],default='expanded')
    parser.add_argument('--frequency-block',type=int,default=2048);parser.add_argument('--initial-state')
    a=parser.parse_args();cfg=load_config(a.config);p=cfg['physics'];si=cfg['si'];root=Path(__file__).resolve().parents[1]
    require_lossless_physics(p)
    if not 30<=a.max_iterations<=1800:parser.error('max-iterations must be30..1800 for bounded local work')
    if a.mirror and a.nyquist_policy!='symmetric':parser.error('--mirror requires explicit --nyquist-policy symmetric')
    code=a.pattern or cfg['geometry']['binary_pattern'] or fresnel_pattern(si['period_m'],si['cell_width_m'],si['wavelength_m'],p['substrate_n'],si['focal_depth_m'])
    if len(code)!=cell_count(si['period_m'],si['cell_width_m']) or set(code)-{'0','1'}:parser.error('Explicit code must reach square corners')
    cfg['geometry']['binary_pattern']=code
    out=new_run(root/'results','grid_vie_case');print(out,flush=True);write_json(out/'config_snapshot.json',cfg)
    # Strict inequality for the propagating-mode Nyquist requirement. Geometry
    # accuracy may require a finer grid than this necessary lower bound.
    minimum=int(np.floor(2*si['period_m']*p['substrate_n']/si['wavelength_m']))+1
    admissible=minimum+minimum%2 if a.mirror else minimum
    n=max(admissible,a.grid_xy);n+=int(a.mirror and n%2!=0);nz=a.z_cells
    legacy_kernels=5*n*n*nz*nz*16
    kernels=legacy_kernels if a.axial_kernel=='dense' else 3*n*n*16
    vector=3*n*n*nz*16;rank=nz if a.basis_size is None else a.basis_size
    coefficient_vector=3*n*n*rank*16
    estimate={'source_grid_requested':a.grid_xy,'minimum_propagating_Nyquist_grid':minimum,
        'minimum_admissible_grid':admissible,
        'necessary_step_m':si['period_m']/minimum,'kernel_storage_bytes_at_required_grid':kernels,
        'one_complex_vector_bytes':vector,'legacy_uncompressed_GMRES32_vector_bytes':32*vector,
        'legacy_dense_kernel_storage_bytes':legacy_kernels,'axial_kernel':a.axial_kernel,
        'basis_vector_bytes_before_material_or_mirror':coefficient_vector,
        'expanded_grid_working_set_upper_estimate_bytes':9*vector,
        'estimate_scope':'Recursive kernels remove axial-square storage; current action still expands full physicalz grid. Nyquist is necessary not sufficient for geometry accuracy.',
        'bounded_implementation_max_grid':256,'full160um_model_validated':False,
        'thin_element_fallback_allowed':False,'formal_optimization_authorized':False}
    estimate.update(memory_preflight(cfg,code,n,nz,rank,a.gmres_restart,a.material_only,a.mirror,a.execution,a.frequency_block))
    write_json(out/'preflight.json',estimate)
    if a.preflight_only:return
    if n!=a.grid_xy or a.grid_xy>256:
        write_json(out/'not_run.json',{'reason':'Small3D prototype cannot resolve this cell inside its bounded implementation. No substitute field generated.',**estimate})
        raise SystemExit('Preflight rejects unresolved/large geometry; see '+str(out/'preflight.json'))
    if psutil.virtual_memory().available<1.5e9:raise MemoryError('Small-model budget must preserve1.5GB system memory')
    started=time.monotonic()
    try:
        mask=material_grid(cfg,code,a.grid_xy);initial=None
        if a.initial_state:
            space=CurrentSpace(mask,nz,material_only=a.material_only,mirror=a.mirror,basis_size=a.basis_size,polarization_axis=p['polarization'])
            initial=load_initial_state(a.initial_state,cfg,code,space,a.nyquist_policy)
        write_json(out/'solver_options.json',{'execution':a.execution,'axial_kernel':a.axial_kernel,'basis_size':a.basis_size,
            'mirror':a.mirror,'material_only':a.material_only,'nyquist_policy':a.nyquist_policy,'gmres_restart':a.gmres_restart,
            'frequency_block':a.frequency_block,'preconditioner':a.preconditioner,
            'initial_state':None if not a.initial_state else {'path':str(Path(a.initial_state).resolve()),'sha256':file_hash(a.initial_state)}})
        solver=GridVIE(period_m=si['period_m'],wavelength_m=si['wavelength_m'],height_m=si['height_m'],
            incident_index=p['incident_n'],substrate_index=p['substrate_n'],relief_index=p['ring_n'],
            material_fraction=mask,z_cells=nz,amplitude=p['amplitude_V_per_m'],polarization_axis=p['polarization'],
            max_iterations=a.max_iterations,axial_kernel=a.axial_kernel,material_only=a.material_only,mirror=a.mirror,
            basis_size=a.basis_size,gmres_restart=a.gmres_restart,nyquist_policy=a.nyquist_policy,preconditioner=a.preconditioner,
            execution=a.execution,frequency_block=a.frequency_block,initial_coefficients=initial)
    except Exception:
        import traceback
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'seconds':time.monotonic()-started,
            'new_FEM_solves':0,'max_iterations':a.max_iterations,'converged_prediction_available':False})
        raise
    spectrum=solver.outgoing_substrate(si['extraction_depth_m'])
    count=cfg['propagation']['target_grid_size'];half=cfg['propagation']['target_half_width_nm']*1e-9
    x=(np.arange(count)+.5)*2*half/count-half;e,h=spectrum.fields_at(si['focal_depth_m'],x,x)
    metrics=disk_powers(e,h,x,x,si['disk_radii_m'],solver.power['incident_power_W'])
    if a.execution=='projected':save_state(out/'current_coefficients.npz',solver.coefficients,solver.space,cfg,code,a.nyquist_policy)
    np.savez_compressed(out/'prediction.npz',x_m=x,y_m=x,E=e,H=h,qx_m=spectrum.qx,qy_m=spectrum.qy,
        E_orders=spectrum.E,H_orders=spectrum.H,target_depth_m=si['focal_depth_m'],source_depth_m=si['extraction_depth_m'],
        metadata_json=json.dumps({'source':'Independent3D globalVIE Python, not COMSOL','reference_fields_used':False,'formal_SOL_validated':False}))
    summary={'solve_info':solver.solve_info,'power':solver.power,'design_plane_disk_metrics':metrics,
        'seconds':time.monotonic()-started,'rss_bytes_at_completion':psutil.Process().memory_info().rss,
        'system_available_bytes_at_completion':psutil.virtual_memory().available,
        'new_FEM_solves':0,'reference_fields_used':False,'full160um_model_validated':False,
        'production_authorized':False,'valid_focus':None,'FWHM_m':None}
    write_json(out/'summary.json',summary)
    fig,ax=plt.subplots(figsize=(6,5),constrained_layout=True)
    im=ax.imshow(downward_poynting(e,h),origin='lower',extent=[-half*1e6,half*1e6,-half*1e6,half*1e6])
    ax.set(title='Small3D VIE: fixed design plane (not validated160umSOL)',xlabel='x(um)',ylabel='y(um)');fig.colorbar(im,ax=ax,label='Downward W/m2')
    fig.savefig(out/'design_plane.png',dpi=150);plt.close(fig)
    print(json.dumps({'seconds':summary['seconds'],'iterations':solver.solve_info['iterations'],
        'relative_residual':solver.solve_info['relative_residual'],'disk_eta':metrics['eta'],
        'production_authorized':False},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
