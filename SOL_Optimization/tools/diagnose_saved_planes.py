"""Guarded re-extraction of saved3D MPH solutions: sampling, modes and reflection.

No solver is called and no original file is overwritten. Each invocation gets
a new result directory. SI units, cell centres, complex total Cartesian E/H.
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
from solopt.configuration import normalized,write_json
from solopt.comsol_backend.worker import new_run
from solopt.comsol_backend.model import start_server,interpolate
from solopt.comsol_backend.background import uniform_transmitted,Z0
from solopt.response_database.store import file_hash
from solopt.propagation.periodic import PeriodicPropagator
from solopt.propagation.diagnostics import modal_plane,direct_orders,field_errors,lowpass_samples


def summarize_plane(E,H,cfg):
    p=cfg['physics'];period=cfg['si']['period_m'];wavelength=cfg['si']['wavelength_m']
    index=complex(p['substrate_n'],-p['substrate_kappa'])
    mode=modal_plane(E,H,period,wavelength,index)
    orders=[(mx,my) for my in range(-1,2) for mx in range(-1,2)]
    direct_e=direct_orders(E,period,orders);direct_h=direct_orders(H,period,orders)
    fft_e=np.array([mode.total_E[:,mode.index(o)[0],mode.index(o)[1]] for o in orders])
    fft_h=np.array([mode.total_H[:,mode.index(o)[0],mode.index(o)[1]] for o in orders])
    operator=PeriodicPropagator(E,H,period,wavelength,index)
    e0=p['amplitude_V_per_m'];h0=e0*abs(index)/Z0
    mask=np.ones(mode.qx.shape,bool);mask[0,0]=False
    return mode,{'power':mode.power(),'max_direct_vs_fft_E_over_E0':float(np.max(abs(direct_e-fft_e))/e0),
        'max_direct_vs_fft_H_over_H0':float(np.max(abs(direct_h-fft_h))/h0),
        'nonzero_order_E_relative_L2':float(np.linalg.norm(mode.total_E[:,mask])/np.linalg.norm(mode.total_E)),
        'nonzero_order_H_relative_L2':float(np.linalg.norm(mode.total_H[:,mask])/np.linalg.norm(mode.total_H)),
        'propagator':operator.diagnostics}


def extract(request):
    request=json.loads(Path(request).read_text(encoding='utf8'))
    out=Path(request['out']);rows=[];client=server=None
    for number,source in enumerate(request['source_jobs']):
        source=Path(source).resolve();task=json.loads((source/'task.json').read_text(encoding='utf8'))
        cfg=normalized(task['config'])
        if task['kind']!='periodic3d' or cfg['geometry']['period_um']>.3000001:
            raise ValueError('Only retained3D small cells<=0.3um supported')
        case=out/f'case_{number}_{task["pattern"]}';case.mkdir()
        write_json(case/'source_task.json',task)
        period=cfg['si']['period_m'];p=cfg['physics'];index=complex(p['substrate_n'],-p['substrate_kappa'])
        source_depth=cfg['si']['extraction_depth_m'];bottom=cfg['comsol']['substrate_depth_nm']*1e-9
        depths=np.array([source_depth,source_depth+(bottom-source_depth)/3,source_depth+2*(bottom-source_depth)/3])
        model_path=source/'solved_TM.mph';digest=file_hash(model_path)
        if client is None:client,server=start_server(cfg)
        try:
            model=client.load(model_path)
            report={'case':number,'pattern':task['pattern'],'source_model':str(model_path),
                'source_model_sha256':digest,'source_task_sha256':file_hash(source/'task.json'),
                'period_m':period,'period_is_not_sampling':True,'new_solves':0,'grids':[]}
            requested=request.get('steps_nm',[60,40,25,10])
            sizes=sorted(set(max(4,int(np.ceil(period/(step*1e-9)))) for step in requested))
            dense=None
            for n in sizes:
                axis=(np.arange(n)+.5)*period/n-period/2
                xx,yy=np.meshgrid(axis,axis,indexing='xy')
                fields=np.array([interpolate(model,np.array([xx.ravel(),yy.ravel(),np.full(xx.size,-d)])).reshape(6,n,n) for d in depths])
                modes=[];plane_rows=[]
                for d,f in zip(depths,fields):
                    mode,summary=summarize_plane(f[:3],f[3:],cfg);modes.append(mode)
                    if len(set(task['pattern']))==1:
                        ae,ah=uniform_transmitted(d,cfg,cfg['si']['height_m'] if task['pattern'][0]=='1' else 0.)
                        summary['analytic_E']=field_errors(f[:3],np.broadcast_to(ae[:,None,None],f[:3].shape),p['amplitude_V_per_m'])
                        summary['analytic_H']=field_errors(f[3:],np.broadcast_to(ah[:,None,None],f[3:].shape),p['amplitude_V_per_m']*abs(index)/Z0)
                    summary['depth_m']=float(d);plane_rows.append(summary)
                comparisons=[]
                for j in (1,2):
                    distance=depths[j]-depths[0]
                    outgoing=PeriodicPropagator(fields[0,:3],fields[0,3:],period,cfg['si']['wavelength_m'],index).fields(distance)
                    bidirectional=modes[0].fields(distance,include_upward=True)
                    propagating=modes[0].fields(distance,include_upward=True,propagating_only=True)
                    reference_prop=modes[j].fields(0,include_upward=True,propagating_only=True)
                    errors={}
                    for name,values,reference in [('outgoing',outgoing,(fields[j,:3],fields[j,3:])),
                            ('bidirectional',bidirectional,(fields[j,:3],fields[j,3:])),
                            ('bidirectional_propagating',propagating,reference_prop)]:
                        errors[name]={k:field_errors(a,b,scale) for k,a,b,scale in zip(('E','H'),values,reference,
                            (p['amplitude_V_per_m'],p['amplitude_V_per_m']*abs(index)/Z0))}
                    order_rows=[]
                    for my in range(-2,3):
                        for mx in range(-2,3):
                            try:iy,ix=modes[0].index((mx,my))
                            except ValueError:continue
                            beta=modes[0].beta[iy,ix];phase=np.exp(-1j*beta*distance)
                            ds=modes[0].down_E[:,iy,ix];dt=modes[j].down_E[:,iy,ix]
                            us=modes[0].up_E[:,iy,ix];ut=modes[j].up_E[:,iy,ix]
                            dhs=modes[0].down_H[:,iy,ix];dht=modes[j].down_H[:,iy,ix]
                            uhs=modes[0].up_H[:,iy,ix];uht=modes[j].up_H[:,iy,ix]
                            def pair(v):return [[float(z.real),float(z.imag)] for z in v]
                            order_rows.append({'order':[mx,my],'beta_per_m':[float(beta.real),float(beta.imag)],
                                'source_down_E':pair(ds),'target_down_E':pair(dt),'source_up_E':pair(us),'target_up_E':pair(ut),
                                'source_down_H':pair(dhs),'target_down_H':pair(dht),'source_up_H':pair(uhs),'target_up_H':pair(uht),
                                'down_phase_error_over_E0':float(np.linalg.norm(dt-ds*phase)/p['amplitude_V_per_m']),
                                'up_phase_error_over_E0':float(np.linalg.norm(ut-us/phase)/p['amplitude_V_per_m']),
                                'down_phase_relative_error':float(np.linalg.norm(dt-ds*phase)/np.linalg.norm(dt)) if np.linalg.norm(dt)>.01*p['amplitude_V_per_m'] else None})
                    comparisons.append({'target_depth_m':float(depths[j]),'distance_m':float(distance),'errors':errors,'orders':order_rows})
                np.savez_compressed(case/f'planes_n{n}.npz',axis_m=axis,depths_m=depths,fields=fields,
                    metadata_json=json.dumps({'source':'COMSOL re-extracted from original saved solution; no solve',
                        'source_model_sha256':digest,'field_type':'complex total E/H','basis':'x,y,z','time':'exp(+i omega t)'}))
                report['grids'].append({'n':n,'actual_step_nm':period/n*1e9,'planes':plane_rows,'comparisons':comparisons})
                np.savez_compressed(case/f'modes_n{n}.npz',qx=modes[0].qx,qy=modes[0].qy,beta=modes[0].beta,
                    down_E=np.array([m.down_E for m in modes]),down_H=np.array([m.down_H for m in modes]),
                    up_E=np.array([m.up_E for m in modes]),up_H=np.array([m.up_H for m in modes]),
                    total_E=np.array([m.total_E for m in modes]),total_H=np.array([m.total_H for m in modes]),
                    metadata_json=json.dumps({'source':'Python modal decomposition of actual COMSOL planes',
                        'origin':'physical x=y=0','source_model_sha256':digest}))
                dense=(n,fields) if dense is None or n>dense[0] else dense
            # Direct opposite-face tangential comparison, identical global basis.
            axis=(np.arange(24)+.5)*period/24-period/2;face_rows=[]
            for depth in depths:
                for comp in (0,1):
                    faces=[]
                    for sign in (-1,1):
                        coords=np.array([axis,axis,np.full(axis.size,-depth)])
                        coords[comp]=np.full(axis.size,sign*period/2)
                        faces.append(interpolate(model,coords))
                    tangents=[i for i in range(3) if i!=comp]
                    face_rows.append({'axis':'xy'[comp],'depth_m':float(depth),
                        'E_t':field_errors(faces[1][tangents],faces[0][tangents],p['amplitude_V_per_m']),
                        'H_t':field_errors(faces[1][np.array(tangents)+3],faces[0][np.array(tangents)+3],p['amplitude_V_per_m']*abs(index)/Z0)})
            report['opposite_faces']=face_rows
            # Same dense field, change only sampling. No new FEM reference implied.
            report['dense_resampling']=[]
            dn,df=dense
            for n in sizes:
                if n==dn:continue
                with np.load(case/f'planes_n{n}.npz') as data:actual=data['fields']
                for lowpass in (False,True):
                    regridded=np.array([lowpass_samples(f,period,(n,n),lowpass=lowpass) for f in df])
                    report['dense_resampling'].append({'n':n,'lowpass':lowpass,
                        'direct_export_vs_dense_E':field_errors(regridded[:,:3].swapaxes(0,1),actual[:,:3].swapaxes(0,1),p['amplitude_V_per_m']),
                        'direct_export_vs_dense_H':field_errors(regridded[:,3:].swapaxes(0,1),actual[:,3:].swapaxes(0,1),p['amplitude_V_per_m']*abs(index)/Z0)})
            # Record actual PML settings. Variable lookup errors are evidence too.
            coord=model.java.component('comp1').coordSystem('pml1')
            report['pml_properties']={}
            for key in list(coord.properties()):
                try:report['pml_properties'][str(key)]=str(coord.getString(str(key)))
                except Exception:pass
            client.remove(model)
            write_json(case/'diagnostic.json',report);rows.append(report)
            print(json.dumps({'case':number,'pattern':task['pattern'],'grids':sizes,'output':str(case)}),flush=True)
        finally:
            if sys.exc_info()[0] is not None or number==len(request['source_jobs'])-1:
                client.disconnect();server.stop()
    write_json(out/'diagnostics.json',{'source':'Actual saved COMSOL3D solutions, no new solve','new_solves':0,
        'numerical_tolerance':.005,'production_authorized':False,'cases':rows})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-job',action='append',default=[])
    parser.add_argument('--_worker')
    args=parser.parse_args()
    if args._worker:extract(args._worker);return
    if not args.source_job:parser.error('At least one saved attempt directory required')
    out=new_run(Path(__file__).resolve().parents[1]/'results','saved3d_diagnostics')
    request={'out':str(out),'source_jobs':[str(Path(p).resolve()) for p in args.source_job]}
    write_json(out/'request.json',request)
    print('Run:',out,flush=True)
    samples=[];aborted=None
    with (out/'console.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(out/'request.json')],stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        started=time.monotonic()
        try:
            while proc.poll() is None:
                try:tree=[psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True)
                except psutil.Error:tree=[]
                rss=0
                for child in tree:
                    try:rss+=child.memory_info().rss
                    except psutil.Error:pass
                available=psutil.virtual_memory().available
                samples.append([time.monotonic()-started,rss,available])
                if rss>5.5e9 or available<1e9 or time.monotonic()-started>1200:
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
    np.savetxt(out/'resources.csv',samples,delimiter=',',header='seconds,tree_rss_bytes,available_bytes')
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted,'new_solves':0})
    print(json.dumps({'out':str(out),'exit_code':proc.returncode,'aborted':aborted}),flush=True)
    if proc.returncode:raise SystemExit(proc.returncode)


if __name__=='__main__':main()
