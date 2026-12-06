"""Freeze bounded input-only3D VIE predictions, then compare saved COMSOL modes."""
from pathlib import Path
import argparse,json,os,sys,time,gc
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import write_json
from solopt.comsol_backend.worker import new_run
from solopt.response_database.store import file_hash
from solopt.coupling.grid_vie import GridVIE,require_lossless_physics
from solopt.geometry.coding import pattern_indices
from solopt.propagation.observables import DownwardOrders,complex_field_error,compare_outputs
from solopt.objectives.power import downward_poynting


def material_grid(cfg,code,n,subpixels=4):
    period=cfg['si']['period_m'];dr=cfg['si']['cell_width_m']
    axis=(np.arange(n)+.5)*period/n-period/2;mask=np.zeros((n,n))
    bits=np.array(list(code),int)
    for iy in range(subpixels):
        for ix in range(subpixels):
            xx=axis[None,:]+((ix+.5)/subpixels-.5)*period/n
            yy=axis[:,None]+((iy+.5)/subpixels-.5)*period/n
            mask+=bits[pattern_indices(xx,yy,period,dr)]/subpixels**2
    return mask


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--case',required=True)
    parser.add_argument('--levels',nargs='+',default=['16x16','24x24','32x32','48x32'])
    a=parser.parse_args();root=Path(__file__).resolve().parents[1];source=Path(a.case).resolve()
    original=json.loads((source/'simulation_summary.json').read_text(encoding='utf8'))
    attempt=source/'job'/original['record']['artifact_relative_directory']
    task=json.loads((attempt/'task.json').read_text(encoding='utf8'));cfg=task['config'];p=cfg['physics']
    require_lossless_physics(p)
    levels=[tuple(map(int,v.split('x'))) for v in a.levels]
    if any(n>64 or nz>64 or n<8 or nz<8 for n,nz in levels):parser.error('Bounded grid8..64')
    out=new_run(root/'results','grid_vie_outputs');print(out,flush=True)
    write_json(out/'request.json',{'case':str(source),'source_task_sha256':file_hash(attempt/'task.json'),
        'task':task,'levels':levels,'reference_fields_used_in_prediction':False,'new_FEM_solves':0})
    records=[];predictions=[];resources=[];started=time.monotonic()
    try:
        # No field/reference arrays are opened until every prediction is frozen.
        for n,nz in levels:
            t=time.monotonic();mask=material_grid(cfg,task['pattern'],n)
            solver=GridVIE(period_m=cfg['si']['period_m'],wavelength_m=cfg['si']['wavelength_m'],
                height_m=cfg['si']['height_m'],incident_index=p['incident_n'],substrate_index=p['substrate_n'],
                relief_index=p['ring_n'],material_fraction=mask,z_cells=nz,amplitude=p['amplitude_V_per_m'])
            spectrum=solver.outgoing_substrate(cfg['si']['extraction_depth_m'])
            path=out/f'prediction_{n}x{nz}.npz'
            np.savez_compressed(path,P=solver.P,material_fraction=mask,qx=spectrum.qx,qy=spectrum.qy,
                E_orders=spectrum.E,H_orders=spectrum.H,z_m=solver.z,
                metadata_json=json.dumps({'source':'Independent globally coupled3D Python VIE, not COMSOL','reference_fields_used':False}))
            row={'grid_xy':n,'z_cells':nz,'seconds':time.monotonic()-t,'solve_info':solver.solve_info,
                'power':solver.power,'prediction_sha256':file_hash(path)}
            records.append(row);predictions.append(spectrum)
            resources.append([time.monotonic()-started,psutil.Process().memory_info().rss,psutil.virtual_memory().available])
            write_json(out/'frozen_predictions.json',records)
            print(n,nz,'iterations',solver.solve_info['iterations'],'T',solver.power['T'],flush=True)
            del solver;gc.collect()
            if resources[-1][1]>2e9 or resources[-1][2]<1.5e9 or time.monotonic()-started>1200:
                raise RuntimeError('Python small-model resource/time budget exceeded')
        fields=attempt/'fields_TM.npz';model=attempt/'solved_TM.mph';digest=file_hash(model)
        with np.load(fields,allow_pickle=False) as f:
            if json.loads(str(f['metadata_json']))['source_model_sha256']!=digest:raise ValueError('Original model hash mismatch')
            reference=DownwardOrders.from_sampled(f['E_fine'],f['H_fine'],cfg['si']['period_m'],
                cfg['si']['wavelength_m'],p['substrate_n'],cfg['si']['extraction_depth_m'])
        x=(np.arange(128)+.5)*cfg['si']['period_m']/128-cfg['si']['period_m']/2
        target=cfg['si']['focal_depth_m'];radii=[v*1e-9/2 for v in cfg['target']['disk_diameters_nm']]
        pin=original['record']['power_audits']['TM']['incident_power'];er,hr=reference.fields_at(target,x,x)
        nzmask=(reference.qx!=0)|(reference.qy!=0)
        images=[]
        for row,prediction in zip(records,predictions):
            np.testing.assert_allclose(prediction.qx,reference.qx,atol=1e-6);np.testing.assert_allclose(prediction.qy,reference.qy,atol=1e-6)
            e,h=prediction.fields_at(target,x,x);images.append(downward_poynting(e,h))
            row['outgoing_modes']=complex_field_error(prediction.E,prediction.H,reference.E,reference.H)
            row['nonzero_outgoing_modes']=complex_field_error(prediction.E[:,nzmask],prediction.H[:,nzmask],reference.E[:,nzmask],reference.H[:,nzmask],
                shared_phase=complex(*row['outgoing_modes']['shared_phase_real_imag']))
            row['design_plane']=compare_outputs(e,h,er,hr,x,x,radii,pin)
            np.savez_compressed(out/f'design_{row["grid_xy"]}x{row["z_cells"]}.npz',x_m=x,y_m=x,E=e,H=h,E_FEM=er,H_FEM=hr)
        changes=[]
        for a,b in zip(predictions,predictions[1:]):
            ea,ha=a.fields_at(target,x,x);eb,hb=b.fields_at(target,x,x)
            changes.append(compare_outputs(ea,ha,eb,hb,x,x,radii,pin))
        summary={'predictions':records,'reference':{'fields_sha256':file_hash(fields),'model_sha256':digest,
                'actual_power_audit':original['record']['power_audits']['TM']},'representation_changes':changes,
            'new_FEM_solves':0,'input_only_prediction':True,'reference_fields_loaded_after_predictions_frozen':True,
            'full160um_model_validated':False,'production_authorized':False,
            'scope':'Small200nm periodic disk3D VIE output test; uncompressed full160um is not local-feasible'}
        write_json(out/'summary.json',summary)
        fig,axes=plt.subplots(1,len(images)+1,figsize=(4*(len(images)+1),4),constrained_layout=True)
        for i,(im,label) in enumerate(list(zip(images,[f'{r["grid_xy"]}x{r["z_cells"]}' for r in records]))+[(downward_poynting(er,hr),'COMSOL mesh0.8')]):
            artist=axes[i].imshow(im,origin='lower',extent=[-100,100,-100,100]);axes[i].set(title=label,xlabel='x(nm)',ylabel='y(nm)');fig.colorbar(artist,ax=axes[i])
        fig.suptitle('Input-only3D VIE / savedFEM:350um design plane,200nm periodic disk')
        fig.savefig(out/'grid_vie_design.png',dpi=140);plt.close(fig)
        (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><h1>三维全局耦合Python小原型</h1><p>全部输入独立预测先冻结，再加载实际COMSOL参考。没有新增FEM。图是200nm周期小圆盘的350μm设计面，不是160μm SOL。</p><img style="width:100%" src="grid_vie_design.png"><p><a href="summary.json">全部误差、表示收敛、资源和功率</a></p>',encoding='utf8')
        assert file_hash(model)==digest
    except Exception:
        import traceback
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'new_FEM_solves':0});raise
    finally:np.savetxt(out/'resources.csv',resources,delimiter=',',header='seconds,rss_bytes,available_bytes')


if __name__=='__main__':main()
