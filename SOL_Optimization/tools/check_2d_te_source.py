"""One guarded TE-only 2D source repair case; never starts 3D or an optimizer.

Run 000 first, then pass its diagnostics.json as --flat-evidence for 010.
Each invocation creates a new directory and preserves the solved MPH and E/H.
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
from solopt.configuration import load_config,write_json,signature
from solopt.comsol_backend.worker import new_run
from solopt.comsol_backend.background import interface_fields,native_to_cylindrical,Z0
from solopt.comsol_backend.dimensional import compare_fields
from solopt.comsol_backend.incident import incident_audit
from solopt.propagation.periodic import PeriodicPropagator
from solopt.propagation.diagnostics import modal_plane
from solopt.response_database.store import file_hash


def validate_scope(cfg,pattern,flat_evidence):
    if cfg['resources']['max_worker_rss_gb']>5.5 or cfg['resources']['reserve_ram_gb']<1.5:
        raise ValueError('Local resources require max_worker_rss_gb<=5.5 and reserve_ram_gb>=1.5')
    p,g,s=cfg['physics'],cfg['geometry'],cfg['comsol']
    width=max(3,s['supercell_cells'])*cfg['si']['cell_width_m']+2*s['guard_nm']*1e-9
    if pattern not in ('000','010') or not np.isclose(width,200e-9,rtol=1e-12,atol=1e-20):
        raise ValueError('Only 200nm-period 000/010 diagnostic strips are authorized')
    if (p['wavelength_nm']!=405. or p['incident_n']!=1. or p['substrate_n']!=2.544217266837
        or p['ring_n']!=2.544217266837 or p['substrate_kappa']!=0. or p['ring_kappa']!=0.
        or p['amplitude_V_per_m']!=1. or g['cell_width_nm']!=50. or g['ring_height_nm']!=150.
        or s['field_order']!=3 or s['substrate_depth_nm']!=250. or s['air_height_nm']!=250.):
        raise ValueError('Keep the fixed 405nm lossless GaN order3 source-audit case')
    if cfg['locality']['numerical_tolerance']!=.005:raise ValueError('Keep the original 0.5% tolerance')
    if pattern=='010':
        if flat_evidence is None:raise ValueError('A passing flat 000 evidence file is required before 010')
        flat=json.loads(Path(flat_evidence).read_text(encoding='utf8'))
        if (flat.get('pattern')!='000' or not flat.get('passed')
            or flat.get('configuration_signature')!=signature(cfg)):
            raise ValueError('Matching passing flat 000 evidence is required before 010')


def diagnostic_passed(report):
    return bool(report['power_passed'] and all(
        all(row['passed'] for row in grid['source_checks']+grid['reference_checks'])
        and grid['propagation_check']['passed'] for grid in report['grids']))


def worker(request_path):
    from solopt.comsol_backend.model import start_server,build_model,solve,export_solution,interpolate
    from solopt.comsol_backend.planar_ports import install_planar_ports
    request=json.loads(Path(request_path).read_text(encoding='utf8'));out=Path(request['out'])
    cfg=request['config'];pattern=request['pattern'];validate_scope(cfg,pattern,request.get('flat_evidence'))
    client=server=None
    try:
        client,server=start_server(cfg)
        model,stats=build_model(client,cfg,out,'planar',pattern)
        variant=install_planar_ports(model,cfg,stats,'TE')
        stats.update(excitation=variant['variant'],substrate_model='homogeneous halfspace truncated by full-field 2D periodic ports',
                     port_settings=variant)
        task={'config':cfg,'kind':'planar','pattern':pattern,'uniform':False,'diagnostic_source':variant}
        write_json(out/'task.json',task);write_json(out/'mesh_info.json',stats);write_json(out/'port_settings.json',variant)
        model.save(out/'model_ports_pre_solve.mph')
        solver=solve(model,cfg,out,'TE',2);_,power=export_solution(model,cfg,out,stats,'TE')
        pin=power['incident_power'];tol=.005
        power_checks={'balance':power['balance_relative']<=tol,
                      'paired_side_flux':abs(sum(power['side_outward']))/pin<=tol,
                      'nonnegative_reflection':power['reflection']>=-tol,
                      'nonnegative_transmission':power['transmission']>=-tol,
                      'independent_source':power['incident_source_check']['passed']}
        report={'source':'COMSOL total complex E/H; analytic/RCWA references separately labeled',
            'pattern':pattern,'polarization':'TE','configuration_signature':signature(cfg),'solver':solver,
            'new_COMSOL_solves':1,'source_model_sha256':file_hash(out/'solved_TE.mph'),'port_settings':variant,
            'power':power,'power_checks':power_checks,'power_passed':all(power_checks.values()),
            'flat_prerequisite':request.get('flat_evidence'),'grids':[],'production_authorized':False}
        rcwa=[]
        if pattern=='010':
            from solopt.coupling.rcwa1d import RCWA1D
            rcwa=[RCWA1D.from_task(task,'TE',n) for n in (81,161)]
            report['independent_reference']='Independent Python RCWA1D N81/N161; NOT COMSOL'
            report['reference_power']=[row.power for row in rcwa]
        else:
            report['independent_reference']='Analytic flat-interface Fresnel E/H; NOT COMSOL'
            r=(1-cfg['physics']['substrate_n'])/(1+cfg['physics']['substrate_n']);t=2/(1+cfg['physics']['substrate_n'])
            report['fresnel']={'r':r,'t':t,'R':r*r,'T':cfg['physics']['substrate_n']*t*t,
                'R_absolute_error':abs(power['reflection']-r*r),'T_absolute_error':abs(power['transmission']-cfg['physics']['substrate_n']*t*t)}
            report['power_passed'] &= max(report['fresnel']['R_absolute_error'],report['fresnel']['T_absolute_error'])<=tol
        z_nm=np.array([225.,275.,350.,-100.,-175.]);representative=None
        for n in (32,64,128):
            x=(np.arange(n)+.5)*stats['width_m']/n-stats['width_m']/2
            fields=[];references=[];source_checks=[];reference_checks=[]
            for z in z_nm*1e-9:
                native=interpolate(model,np.array([x,np.full(n,z)]))
                actual=np.concatenate([native_to_cylindrical(native[:3]),native_to_cylindrical(native[3:])]);fields.append(actual)
                if rcwa:
                    reference=np.concatenate(rcwa[-1].fields(x,z));coarse=np.concatenate(rcwa[0].fields(x,z))
                    convergence=compare_fields(coarse,reference)
                else:
                    e,h=interface_fields(np.full(n,z),cfg,'TE')
                    reference=np.concatenate([native_to_cylindrical(e),native_to_cylindrical(h)]);convergence=None
                references.append(reference)
                check=compare_fields(actual,reference);check.update(physical_z_m=float(z),reference_convergence=convergence)
                if convergence is not None:check['passed'] &= convergence['passed']
                reference_checks.append(check)
                if z>0:
                    audit=incident_audit(actual[:3],actual[3:],stats['width_m'],cfg['si']['wavelength_m'],1.,z,polarization='TE')
                    modes=modal_plane(np.repeat(actual[:3,None,:],2,axis=1),np.repeat(actual[3:,None,:],2,axis=1),stats['width_m'],cfg['si']['wavelength_m'],1.)
                    iy,ix=modes.index((0,0));h=modes.down_H[:,iy,ix]*np.exp(-2j*np.pi*z/cfg['si']['wavelength_m'])
                    audit['zero_order_global_phase_H_A_per_m']=[[float(v.real),float(v.imag)] for v in h]
                    source_checks.append(audit)
            fields=np.asarray(fields);references=np.asarray(references)
            p=PeriodicPropagator(np.repeat(fields[3,:3,None,:],2,axis=1),np.repeat(fields[3,3:,None,:],2,axis=1),
                stats['width_m'],cfg['si']['wavelength_m'],cfg['physics']['substrate_n'])
            predicted=np.concatenate(p.fields(75e-9))[:,0,:]
            propagation=compare_fields(predicted,fields[4])
            np.savez_compressed(out/f'audit_planes_n{n}.npz',x_m=x,physical_z_nm=z_nm,COMSOL_fields=fields,
                reference_fields=references,propagated_from_100nm=predicted,
                metadata_json=json.dumps({'COMSOL_fields':'actual complex total E/H from solved_TE.mph',
                'reference_fields':report['independent_reference'],'basis':'physical x,y,z',
                'phase':'exp(+i omega t), fixed Einc(z=0)=+Ey','source_model_sha256':report['source_model_sha256']}))
            report['grids'].append({'n':n,'source_checks':source_checks,'reference_checks':reference_checks,'propagation_check':propagation})
            representative=(x,fields,references)
        report['passed']=diagnostic_passed(report)
        write_json(out/'diagnostics.json',report)
        # Fixed complex components and scales, without phase/amplitude fitting.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x,fields,references=representative;fig,axs=plt.subplots(2,2,figsize=(10,6))
        for ax,component,scale,label in [(axs[0,0],1,1.,'Ey real'),(axs[0,1],1,1.,'Ey imaginary'),
                                       (axs[1,0],3,Z0,'Z0 Hx real'),(axs[1,1],3,Z0,'Z0 Hx imaginary')]:
            operation=np.imag if 'imaginary' in label else np.real
            ax.plot(x*1e9,operation(fields[3,component]*scale),label='COMSOL')
            ax.plot(x*1e9,operation(references[3,component]*scale),'--',label='Fresnel' if not rcwa else 'RCWA161')
            ax.set(xlabel='x (nm)',ylabel=label);ax.grid(alpha=.25);ax.legend()
        fig.suptitle(f'2D TE {pattern}, depth 100nm; fixed E0 and global phase; passed={report["passed"]}')
        fig.tight_layout();fig.savefig(out/'complex_fields.png',dpi=150);plt.close(fig)
        client.remove(model)
        print(json.dumps({'passed':report['passed'],'out':str(out),'power_passed':report['power_passed']}),flush=True)
    except Exception as exc:
        write_json(out/'failure.json',{'type':type(exc).__name__,'error':str(exc)})
        raise
    finally:
        if client is not None:client.disconnect();server.stop()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/dimensional_strip_reference.json')
    parser.add_argument('--pattern',choices=['000','010']);parser.add_argument('--flat-evidence');parser.add_argument('--_worker')
    args=parser.parse_args(argv)
    if args._worker:worker(args._worker);return 0
    cfg=load_config(args.config);validate_scope(cfg,args.pattern,args.flat_evidence)
    out=new_run(Path(__file__).resolve().parents[1]/'results','te_source_repair');print('Run:',out,flush=True)
    flat=str(Path(args.flat_evidence).resolve()) if args.flat_evidence else None
    write_json(out/'config_snapshot.json',cfg);write_json(out/'request.json',{'out':str(out),'config':cfg,'pattern':args.pattern,'flat_evidence':flat})
    samples=[];aborted=None;started=time.monotonic()
    with (out/'console.log').open('w',encoding='utf8') as stream:
        proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(out/'request.json')],stdout=stream,stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        write_json(out/'active_worker.json',{'pid':proc.pid})
        try:
            while proc.poll() is None:
                rss=0
                try:
                    for child in [psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True):
                        try:rss+=child.memory_info().rss
                        except psutil.Error:pass
                except psutil.Error:pass
                available=psutil.virtual_memory().available;samples.append([time.monotonic()-started,rss,available])
                if rss>cfg['resources']['max_worker_rss_gb']*1e9 or available<cfg['resources']['reserve_ram_gb']*1e9 or time.monotonic()-started>1200:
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
    np.savetxt(out/'resources.csv',samples,delimiter=',',header='seconds,tree_rss_bytes,system_available_bytes')
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted,'sampled_peak_rss_bytes':max((row[1] for row in samples),default=0),
                                   'minimum_system_available_bytes':min((row[2] for row in samples),default=0),'seconds':time.monotonic()-started})
    if proc.returncode or aborted:raise RuntimeError(f'Inspect {out/"console.log"}')
    report=json.loads((out/'diagnostics.json').read_text(encoding='utf8'))
    print(json.dumps({'out':str(out),'passed':report['passed']}),flush=True)
    return 0 if report['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
