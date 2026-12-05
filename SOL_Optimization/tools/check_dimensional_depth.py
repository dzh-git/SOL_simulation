"""Bounded 2D/extruded3D and substrate-depth experiments. Never optimizes.

--kind starts ONE new guarded task. --source-job only re-extracts retained MPH.
Each invocation writes fresh evidence; no historical configurations are changed.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
import numpy as np
import psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import load_config,normalized,write_json
from solopt.comsol_backend.worker import new_run,run_task
from solopt.comsol_backend.dimensional import extrusion_plan,depth_pairs_nm,compare_fields,comparable_pair
from solopt.comsol_backend.background import native_to_cylindrical
from solopt.comsol_backend.incident import incident_audit
from solopt.propagation.periodic import PeriodicPropagator
from solopt.propagation.diagnostics import modal_plane
from solopt.response_database.store import file_hash


def analyze(request_path):
    from solopt.comsol_backend.model import start_server,interpolate
    request=json.loads(Path(request_path).read_text(encoding='utf8'))
    out=Path(request['out']);client=server=None;rows=[];saved=[]
    try:
        for number,source in enumerate(request['sources']):
            source=Path(source);task=json.loads((source/'task.json').read_text(encoding='utf8'))
            cfg=normalized(task['config']);stats=json.loads((source/'mesh_info.json').read_text(encoding='utf8'))
            width=stats['width_m'];dim=stats['dimension'];p=cfg['physics'];lam=cfg['si']['wavelength_m']
            if width>.3000001e-6 or cfg['comsol']['substrate_depth_nm']>1000.0001:
                raise ValueError('Diagnostic limits: width<=0.3um, depth<=1um')
            if dim==3 and cfg['comsol']['reference3d_order']!=2:raise ValueError('Only second-order3D diagnostic')
            if client is None:client,server=start_server(cfg)
            model_path=source/'solved_TM.mph';model=client.load(model_path)
            case=out/f'case_{number}';case.mkdir()
            pairs=depth_pairs_nm(cfg['comsol']['substrate_depth_nm'])
            depths=sorted(set(d for pair in pairs for d in pair))
            index=complex(p['substrate_n'],-p['substrate_kappa'])
            report={'source_model':str(model_path),'source_model_sha256':file_hash(model_path),
                    'source_task_sha256':file_hash(source/'task.json'),'source_task':task,'mesh':stats,
                    'new_solves_in_extraction':0,'production_authorized':False,'grids':[]}
            for n in request.get('grids',[32,64]):
                if n not in (32,64,128):raise ValueError('Diagnostic grids are bounded at32/64/128')
                axis=(np.arange(n)+.5)*width/n-width/2
                xx,yy=np.meshgrid(axis,axis,indexing='xy')
                def sample(z):
                    if dim==3:return interpolate(model,np.array([xx.ravel(),yy.ravel(),np.full(xx.size,z)])).reshape(6,n,n)
                    f=interpolate(model,np.array([axis,np.full(n,z)]))
                    physical=np.concatenate([native_to_cylindrical(f[:3]),native_to_cylindrical(f[3:])])
                    return np.repeat(physical[:,None,:],n,axis=1)
                fields=np.array([sample(-d*1e-9) for d in depths])
                planes=[];modes=[]
                for d,f in zip(depths,fields):
                    prop=PeriodicPropagator(f[:3],f[3:],width,lam,index)
                    mode=modal_plane(f[:3],f[3:],width,lam,index);modes.append(mode)
                    en=np.linalg.norm(mode.total_E)
                    planes.append({'depth_nm':d,'diagnostics':prop.diagnostics,'directional_power':mode.power(),
                        'evanescent_E_spectral_fraction':float(np.linalg.norm(mode.total_E[:,~mode.propagating])**2/en**2),
                        'y_variation':compare_fields(f,np.broadcast_to(f.mean(axis=1,keepdims=True),f.shape))})
                comparisons=[]
                for a,b in pairs:
                    ia,ib=depths.index(a),depths.index(b);f=fields[ia];distance=(b-a)*1e-9
                    prop=PeriodicPropagator(f[:3],f[3:],width,lam,index)
                    propagated=np.concatenate(prop.fields(distance))
                    # Filter BOTH propagated and reference fields for this separate diagnostic.
                    predicted_prop=np.concatenate(modes[ia].fields(distance,propagating_only=True))
                    ref_prop=np.concatenate(modes[ib].fields(0,include_upward=True,propagating_only=True))
                    comparisons.append({'source_depth_nm':a,'target_depth_nm':b,
                        'outgoing_total':compare_fields(propagated,fields[ib]),
                        'propagating_only':compare_fields(predicted_prop,ref_prop)})
                air_z_nm=[225.,275.,350.]
                air=np.array([sample(z*1e-9) for z in air_z_nm])
                air_checks=[incident_audit(f[:3],f[3:],width,lam,p['incident_n'],z*1e-9,
                              p['amplitude_V_per_m'],polarization='TM',tolerance=.005)
                            for z,f in zip(air_z_nm,air)]
                np.savez_compressed(case/f'planes_n{n}.npz',axis_m=axis,depths_nm=depths,fields=fields,
                    air_z_nm=air_z_nm,air_fields=air,metadata_json=json.dumps({'source':'COMSOL saved solution re-extraction',
                        'new_solves':0,'time':'exp(+i omega t)','basis':'physical x,y,z','field':'complex total E/H',
                        'source_model_sha256':report['source_model_sha256']}))
                report['grids'].append({'n':n,'step_nm':width/n*1e9,'planes':planes,'comparisons':comparisons,
                                       'incident_z_nm':air_z_nm,'incident_checks':air_checks})
                if n==64:saved.append({'width':width,'task':task,'depths':depths,'fields':fields,'case':number})
            report['sampling_scope']='32/64 (optional128) grids independently evaluated, no shifted-grid pointwise subtraction'
            write_json(case/'diagnostics.json',report);rows.append(report)
            write_json(out/'diagnostics.json',{'cases':rows,'production_authorized':False})
            client.remove(model)
        if len(saved)==2:
            a,b=saved
            equivalent=comparable_pair(a['task'],b['task'],a['width'],b['width'])
            pair_rows=[]
            for d in sorted(set(a['depths'])&set(b['depths'])):
                pair_rows.append({'depth_nm':d,'fixed_complex_comparison':compare_fields(b['fields'][b['depths'].index(d)],a['fields'][a['depths'].index(d)])})
            write_json(out/'pair_comparison.json',{'case_a':a['case'],'case_b':b['case'],'equivalent_dimensions':equivalent,
                       'comparison':'B versus A, absolute coordinates and prescribed source; no fitted amplitude/phase',
                       'planes':pair_rows,'production_authorized':False})
    finally:
        if client is not None:client.disconnect();server.stop()


def guarded_analysis(out,sources,grids=(32,64)):
    request=out/'request.json';write_json(request,{'out':str(out),'sources':sources,'grids':list(grids)})
    samples=[];aborted=None
    with (out/'console.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_analyze',str(request)],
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
                available=psutil.virtual_memory().available
                samples.append([time.monotonic()-started,rss,available])
                if rss>5.5e9 or available<1.5e9 or time.monotonic()-started>1200:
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
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted})
    if proc.returncode or aborted:raise RuntimeError(f'Inspect {out/"console.log"}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config');parser.add_argument('--pattern')
    parser.add_argument('--kind',choices=['planar','extruded3d','periodic3d'])
    parser.add_argument('--source-job',action='append',default=[])
    parser.add_argument('--dense-grid',action='store_true',help='Read-only128-grid sensitivity, no additional FEM solve')
    parser.add_argument('--_analyze');args=parser.parse_args()
    if args._analyze:analyze(args._analyze);return
    root=Path(__file__).resolve().parents[1]
    if args.kind:
        if args.source_job:parser.error('Use either a new solve or saved sources')
        cfg=load_config(args.config)
        if cfg['comsol']['substrate_depth_nm']>1000 or cfg['comsol']['reference3d_order']!=2:
            parser.error('At most1um depth and second-order3D')
        if cfg['resources']['max_worker_rss_gb']>5.5 or cfg['resources']['reserve_ram_gb']<1.5:
            parser.error('Keep local max5.5GB and reserve>=1.5GB')
        if args.kind in ('planar','extruded3d'):extrusion_plan(cfg,args.pattern)
        else:
            from run_small_comsol_case import validate_case
            validate_case(cfg,args.kind,args.pattern)
            if cfg['geometry']['period_um']>.3:parser.error('Local3D period must be<=0.3um')
        out=new_run(root/'results','dimensional_depth')
        write_json(out/'config_snapshot.json',cfg)
        print('Run:',out,flush=True)
        record=run_task(cfg,out/'job',args.kind,args.pattern)
        sources=[record['artifact_directory']]
    else:
        if not 1<=len(args.source_job)<=2:parser.error('One or two saved source jobs required')
        out=new_run(root/'results','dimensional_depth_extract')
        sources=[str(Path(p).resolve()) for p in args.source_job]
        print('Run:',out,flush=True)
    extraction=out/'extraction';extraction.mkdir()
    guarded_analysis(extraction,sources,(32,64,128) if args.dense_grid else (32,64))
    print('Diagnostic evidence:',extraction,flush=True)


if __name__=='__main__':main()
