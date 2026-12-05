"""Bounded COMSOL Cut Plane quadrature of retained total E/H, without solve.

Creates result nodes only in memory. Original model and configuration stay
unchanged. Every invocation creates fresh evidence, including failures.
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
from solopt.configuration import write_json
from solopt.comsol_backend.worker import new_run
from solopt.response_database.store import file_hash


def worker(request_path):
    from solopt.comsol_backend.model import start_server
    from jpype import JInt
    r=json.loads(Path(request_path).read_text(encoding='utf8'))
    source=Path(r['source']);out=Path(r['output'])
    task=json.loads((source/'task.json').read_text(encoding='utf8'))
    stats=json.loads((source/'mesh_info.json').read_text(encoding='utf8'))
    if stats['dimension']!=3 or stats['width_m']>.3000001e-6:
        raise ValueError('Only retained 3D diagnostic cells <=0.3um')
    model_path=source/'solved_TM.mph';before=file_hash(model_path)
    if before!=r['source_model_sha256']:raise ValueError('Model hash changed before loading')
    client=server=None;rows=[];coeffs=[]
    try:
        client,server=start_server(task['config']);model=client.load(model_path)
        j=model.java;width=stats['width_m']
        j.result().dataset().create('modal_cut','CutPlane')
        cut=j.result().dataset('modal_cut')
        cut.set('data','dset1');cut.set('planetype','quick');cut.set('quickplane','xy')
        j.result().numerical().create('modal_integral','IntSurface')
        integral=j.result().numerical('modal_integral')
        integral.set('data','modal_cut');integral.set('method','integration')
        integral.set('intorderactive','on')
        fields=['ewfd.Ex','ewfd.Ey','ewfd.Ez','ewfd.Hx','ewfd.Hy','ewfd.Hz']
        expr=['1']
        for mx,my in r['orders']:
            phase=f'exp(2*pi*i*(({mx})*x+({my})*y)/({width:.17g}[m]))'
            expr.extend([f'({f})*({phase})' for f in fields])
        integral.set('expr',expr)
        for z in r['planes_z_nm']:
            cut.set('quickz',f'{z:.17g}[nm]')
            for order in r['integration_orders']:
                integral.set('intorder',JInt(order))
                started=time.monotonic()
                values=np.asarray(integral.getReal(),float).ravel()+1j*np.asarray(integral.getImag(),float).ravel()
                if len(values)!=len(expr) or not np.isfinite(values).all():
                    raise RuntimeError('Nonfinite/incomplete Cut Plane integral')
                area=values[0]
                if abs(area/width**2-1)>1e-7:raise RuntimeError(f'Cut Plane area mismatch: {area}')
                # Normalize by prescribed physical area, not a fitted field scale.
                coeff=values[1:].reshape(len(r['orders']),6)/width**2
                rows.append({'physical_z_nm':z,'integration_order':order,
                             'area_m2':float(area.real),'area_relative_error':float(abs(area/width**2-1)),
                             'seconds':time.monotonic()-started})
                coeffs.append(coeff)
                np.savez_compressed(out/'projection.npz',orders=r['orders'],coefficients=coeffs,
                    plane_z_nm=[x['physical_z_nm'] for x in rows],
                    integration_order=[x['integration_order'] for x in rows],
                    metadata_json=json.dumps({'source':'COMSOL CutPlane + IntSurface on retained solution',
                        'basis':'physical Cartesian total E/H','Fourier':'mean(F exp(+i q.r))',
                        'source_model_sha256':before,'new_solves':0}))
                write_json(out/'progress.json',{'rows':rows,'new_solves':0,'production_authorized':False})
                print(f'z={z:g}nm integration_order={order} area={area.real:.10g}',flush=True)
        client.remove(model)
    finally:
        if client is not None:client.disconnect()
        if server is not None:server.stop()
        after=file_hash(model_path)
        write_json(out/'model_integrity.json',{'sha256_before':before,'sha256_after':after,'unchanged':before==after})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-job')
    parser.add_argument('--orders',nargs='+',default=['0,0','1,0','-1,0','18,0','-18,0','19,0','-19,0','56,0','-56,0','60,0','-60,0'])
    parser.add_argument('--planes-z-nm',nargs='+',type=float,default=[225.,275.,350.])
    parser.add_argument('--integration-orders',nargs='+',type=int,default=[8,16,24])
    parser.add_argument('--_worker');args=parser.parse_args()
    if args._worker:worker(args._worker);return
    if not args.source_job:parser.error('--source-job is required')
    source=Path(args.source_job).resolve()
    task=json.loads((source/'task.json').read_text(encoding='utf8'))
    stats=json.loads((source/'mesh_info.json').read_text(encoding='utf8'))
    cfg=task['config'];bottom=-cfg['comsol']['substrate_depth_nm'];top=cfg['geometry']['ring_height_nm']+cfg['comsol']['air_height_nm']
    orders=[list(map(int,x.split(','))) for x in args.orders]
    if not 1<=len(orders)<=16 or any(len(x)!=2 or max(map(abs,x))>64 for x in orders):
        parser.error('At most16 bounded (mx,my) orders with |m|<=64')
    if not 1<=len(args.planes_z_nm)<=6 or any(not np.isfinite(z) or not bottom<z<top or 0<=z<=cfg['geometry']['ring_height_nm'] for z in args.planes_z_nm):
        parser.error('At most6 homogeneous air/GaN interior planes')
    if not 1<=len(args.integration_orders)<=4 or any(n<4 or n>40 for n in args.integration_orders):
        parser.error('Integration orders4..40, at most4')
    project=Path(__file__).resolve().parents[1];out=new_run(project/'results','native_modal_projection')
    r={'source':str(source),'output':str(out),'source_width_m':stats['width_m'],'orders':orders,'planes_z_nm':args.planes_z_nm,
       'integration_orders':args.integration_orders,'source_model_sha256':file_hash(source/'solved_TM.mph'),
       'source_task_sha256':file_hash(source/'task.json'),'source_task':task,'new_solves':0}
    write_json(out/'request.json',r);print(out,flush=True)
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
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted,'new_solves':0})
    if proc.returncode or aborted:raise RuntimeError(f'Projection failed; preserved {out/"console.log"}')


if __name__=='__main__':main()
