"""Small same-mesh PML geometry A/B. Defaults to read-only coordinate audit."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
import numpy as np
import psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import normalized,write_json
from solopt.comsol_backend.worker import new_run
from solopt.comsol_backend.model import start_server,solve,export_solution
from solopt.comsol_backend.diagnostics import apply_vertical_pml,pml_coordinate_audit
from solopt.coupling.experiments import _uniform_height_check,propagation_plane_check
from solopt.response_database.store import file_hash


def worker(request_path):
    request=json.loads(Path(request_path).read_text(encoding='utf8'));out=Path(request['out']);client=server=None;rows=[]
    try:
        for number,source in enumerate(request['source_jobs']):
            source=Path(source);task=json.loads((source/'task.json').read_text(encoding='utf8'))
            cfg=normalized(task['config']);stats=json.loads((source/'mesh_info.json').read_text(encoding='utf8'))
            if stats['dimension']!=3 or cfg['geometry']['period_um']>.3000001:raise ValueError('Only3D cells<=0.3um')
            if client is None:client,server=start_server(cfg)
            model_path=source/'solved_TM.mph';model=client.load(model_path)
            case=out/f'case_{number}_{task["pattern"]}';case.mkdir()
            row={'source_model':str(model_path),'source_model_sha256':file_hash(model_path),'source_task':task,
                'original_coordinate_audit':pml_coordinate_audit(model,cfg,stats),'new_solves':0}
            if request.get('physics_audit'):
                from solopt.comsol_backend.physics_audit import audit_physics
                row['physics_audit']=audit_physics(model,cfg,stats)
                from solopt.comsol_backend.model import power_audit
                row['current_independent_power_audit']=power_audit(model,cfg,stats,stats['dimension'])
            write_json(case/'audit_before.json',row)
            if request['solve']:
                if request.get('variant')=='uniform_axial80':
                    from jpype import JInt
                    if len(set(task['pattern']))!=1:raise ValueError('Uniform mesh convergence only')
                    mesh=model.java.component('comp1').mesh('mesh1')
                    tags=[str(t) for t in mesh.feature().tags() if str(t).startswith('sc_sweep_')]
                    if not tags:raise ValueError('Retained uniform mapped/swept mesh required')
                    for tag in tags:mesh.feature(tag).feature('sc_axial').set('elemcount',JInt(80))
                    model.save(case/'before_mesh_refinement.mph');mesh.run()
                    stats['original_elements']=stats['elements'];stats['elements']=int(mesh.getNumElem())
                    variant={'variant':'uniform_fullfield_axial80','changed':'Only layers per original stacked domain40to80; existing ports/physics untouched'}
                elif request.get('variant','pml_vertical')=='fullfield_ports':
                    from solopt.comsol_backend.ports import install_uniform_ports
                    variant=install_uniform_ports(model,cfg,stats,task['pattern'])
                elif request.get('variant','pml_vertical')=='structured_mesh':
                    from solopt.comsol_backend.structured_control import install_uniform_stack
                    variant=install_uniform_stack(model,cfg,task['pattern'],transverse_elements=2,layers_per_domain=40)
                    write_json(case/'structured_mesh_plan.json',variant)
                    model.save(case/'structured_before_mesh.mph')
                    model.java.component('comp1').mesh('mesh1').run()
                    stats['original_elements']=stats['elements']
                    stats['elements']=int(model.java.component('comp1').mesh('mesh1').getNumElem())
                    stats['diagnostic_mesh']='uniform2x2x40_per_domain'
                elif request.get('variant','pml_vertical')=='mirror_lateral':
                    if len(set(task['pattern']))!=1:raise ValueError('Uniform analytic controls only for this lateral-boundary diagnostic')
                    ewfd=model.java.component('comp1').physics('ewfd')
                    ewfd.feature().remove('pcx');ewfd.feature().remove('pcy')
                    ewfd.create('mirror_pmcy','PerfectMagneticConductor',2)
                    ewfd.feature('mirror_pmcy').selection().named('periodic_y')
                    variant={'variant':'equivalent_uniform_lateral_PEC_x_PMC_y',
                        'note':'Default exterior PEC on both x faces; explicit PMC on both y faces. Same original mesh/PML/material/background.'}
                else:
                    variant=apply_vertical_pml(model,stats['bottom_m'],stats['top_m'],cfg['comsol']['pml_nm']*1e-9,3)
                task['diagnostic_variant']=variant;write_json(case/'task.json',task);write_json(case/'mesh_info.json',stats)
                # Geometry and mesh are retained from the exact saved model.
                row['variant']=variant;row['new_solves']=1
                row['solver']=solve(model,cfg,case,'TM',3)
                fields,audit=export_solution(model,cfg,case,stats,'TM')
                row['power']=audit
                if request.get('variant') in ('fullfield_ports','uniform_axial80'):
                    from solopt.comsol_backend.physics_audit import audit_physics
                    row['physics_audit_after']=audit_physics(model,cfg,stats)
                else:row['coordinate_audit_after']=pml_coordinate_audit(model,cfg,stats,request.get('variant','pml_vertical')=='pml_vertical')
                row['propagation']=propagation_plane_check(fields,cfg['si']['period_m'],cfg['si']['wavelength_m'],
                    complex(cfg['physics']['substrate_n'],-cfg['physics']['substrate_kappa']),.005)
                if len(set(task['pattern']))==1:
                    row['analytic']=_uniform_height_check(fields,cfg,cfg['si']['height_m'] if task['pattern'][0]=='1' else 0.)
            write_json(case/'diagnostic.json',row);rows.append(row)
            write_json(out/'results.json',rows)
            print(json.dumps({'case':number,'new_solves':row['new_solves'],'analytic':row.get('analytic'),
                'propagation':row.get('propagation'),'out':str(case)}),flush=True)
            client.remove(model)
    finally:
        if client is not None:client.disconnect();server.stop()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-job',action='append',default=[]);parser.add_argument('--solve',action='store_true')
    parser.add_argument('--variant',choices=['pml_vertical','mirror_lateral','structured_mesh','fullfield_ports','uniform_axial80'],default='pml_vertical')
    parser.add_argument('--physics-audit',action='store_true',help='Read evaluated materials/total-background-relative fields; no solve unless --solve')
    parser.add_argument('--_worker');args=parser.parse_args()
    if args._worker:worker(args._worker);return
    if not 1<=len(args.source_job)<=2:parser.error('One or two retained small3D jobs required')
    out=new_run(Path(__file__).resolve().parents[1]/'results','vertical_pml_probe')
    write_json(out/'request.json',{'out':str(out),'source_jobs':[str(Path(p).resolve()) for p in args.source_job],'solve':args.solve,'variant':args.variant,'physics_audit':args.physics_audit})
    print('Run:',out,flush=True);samples=[];aborted=None
    with (out/'console.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(out/'request.json')],stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        write_json(out/'active_worker.json',{'pid':proc.pid});started=time.monotonic()
        try:
            while proc.poll() is None:
                try:tree=[psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True)
                except psutil.Error:tree=[]
                rss=0
                for child in tree:
                    try:rss+=child.memory_info().rss
                    except psutil.Error:pass
                available=psutil.virtual_memory().available;samples.append([time.monotonic()-started,rss,available])
                if rss>5.5e9 or available<1e9 or time.monotonic()-started>1200:aborted='resource_or_time_limit';break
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
    np.savetxt(out/'resources.csv',samples,delimiter=',',header='seconds,tree_rss_bytes,available_bytes')
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted})
    print(json.dumps({'out':str(out),'exit_code':proc.returncode,'aborted':aborted}),flush=True)
    if proc.returncode:raise SystemExit(proc.returncode)


if __name__=='__main__':main()
