"""Read saved small3D COMSOL fields; compare propagating outputs only.

No new solves or model edits. Original full-spectrum checks remain intact.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.comsol_backend.worker import new_run
from solopt.configuration import write_json
from solopt.response_database.store import file_hash
from solopt.propagation.observables import DownwardOrders,compare_outputs,complex_field_error
from solopt.propagation.diagnostics import modal_plane
from solopt.objectives.power import downward_poynting
from solopt.nearfield.thin_preview import square_preview


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cases',nargs='+',required=True)
    a=parser.parse_args();root=Path(__file__).resolve().parents[1];out=new_run(root/'results','disk_output_comparison')
    print(out,flush=True);sources=[];spectra=[];rows=[];maps=[]
    for name in a.cases:
        source=Path(name).resolve();result=json.loads((source/'simulation_summary.json').read_text())
        attempt=source/'job'/result['record']['artifact_relative_directory']
        cfg=json.loads((attempt/'task.json').read_text())['config'];p=cfg['physics'];period=cfg['si']['period_m']
        path=attempt/'fields_TM.npz';model=attempt/'solved_TM.mph';before=file_hash(model)
        f=np.load(path,allow_pickle=False);meta=json.loads(str(f['metadata_json']))
        if before!=meta['source_model_sha256']:raise ValueError('Original solved model hash mismatch')
        kwargs=dict(period_m=period,wavelength_m=cfg['si']['wavelength_m'],index=p['substrate_n'],source_depth_m=cfg['si']['extraction_depth_m'])
        coarse=DownwardOrders.from_sampled(f['E'],f['H'],**kwargs)
        fine=DownwardOrders.from_sampled(f['E_fine'],f['H_fine'],**kwargs)
        check=DownwardOrders.from_sampled(f['check_E'],f['check_H'],**dict(kwargs,source_depth_m=float(f['check_depth_m'])))
        # Only the propagating air orders determine actual illuminating power.
        air=modal_plane(f['incident_E'],f['incident_H'],period,cfg['si']['wavelength_m'],p['incident_n'])
        inc=air.down_E[:,air.propagating];zero=((abs(air.qx)<1e-4)&(abs(air.qy)<1e-4)&air.propagating)
        prescribed=np.zeros_like(inc);iz=np.flatnonzero(zero[air.propagating])[0]
        prescribed[0,iz]=p['amplitude_V_per_m']*np.exp(1j*2*np.pi*p['incident_n']/cfg['si']['wavelength_m']*float(f['incident_z_m']))
        incoming_error=float(np.linalg.norm(inc-prescribed)/abs(p['amplitude_V_per_m']))
        original_power=result['record']['power_audits']['TM'];pin=original_power['incident_power']
        x=(np.arange(128)+.5)*period/128-period/2
        target=cfg['si']['focal_depth_m'];radii=[v*1e-9/2 for v in cfg['target']['disk_diameters_nm']]
        e,h=fine.fields_at(target,x,x);er,hr=check.fields_at(target,x,x);ec,hc=coarse.fields_at(target,x,x)
        cfg['geometry']['binary_pattern']=result['pattern']
        ep,hp,preview=square_preview(cfg,256,x,research=True)
        row={'source_directory':source.name,'model_sha256':before,'fields_sha256':file_hash(path),
            'propagating_air_incident_fixed_scale_error':incoming_error,
            'propagating_air_incident_passes_0p5percent':incoming_error<=.005,
            'original_full_spectrum_incident_error':original_power['incident_source_check']['incoming_fixed_scale_field_error'],
            'original_power_audit':original_power,'original_full_spectrum_propagation':result['propagation_check'],
            'source_sampling_outputs':compare_outputs(ec,hc,e,h,x,x,radii,pin),
            'source_to_check_plane_propagating_outputs':compare_outputs(e,h,er,hr,x,x,radii,pin),
            'thin_preview_vs_FEM':compare_outputs(ep,hp,e,h,x,x,radii,pin),
            'thin_preview_scope':preview,
            'outgoing_total_T':fine.power_W()/pin,
            'nonzero_outgoing_power_over_Pin':float(np.sum(downward_poynting(fine.E[:,(fine.qx!=0)|(fine.qy!=0)],fine.H[:,(fine.qx!=0)|(fine.qy!=0)]))*period**2/pin),
            'propagating_orders_xy':np.round(np.stack([fine.qx,fine.qy],axis=1)*period/(2*np.pi)).astype(int).tolist(),
            'new_FEM_solves_by_this_postprocessor':0}
        rows.append(row);spectra.append(fine);sources.append(source.name);maps.append((e,h,x))
        np.savez_compressed(out/(source.name+'.npz'),qx_m=fine.qx,qy_m=fine.qy,E_orders=fine.E,H_orders=fine.H,
            E_design=e,H_design=h,x_m=x,target_depth_m=target,source_depth_m=fine.source_depth_m,
            metadata_json=json.dumps({'source':'Derived from actual saved COMSOL complexE/H; Python propagation',
                'original_model_sha256':before,'full3D_SOL_validated':False}))
        assert file_hash(model)==before
    convergence=None
    if len(rows)>1:
        ref=spectra[-1];x=maps[-1][2];cfg=json.loads((Path(a.cases[-1])/'config_snapshot.json').read_text())
        radii=[v*1e-9/2 for v in cfg['target']['disk_diameters_nm']];pin=rows[-1]['original_power_audit']['incident_power']
        er,hr=maps[-1][:2];e,h=spectra[0].fields_at(cfg['si']['focal_depth_m'],x,x)
        convergence={'cases':[sources[0],sources[-1]],'outgoing_complex_modes':complex_field_error(spectra[0].E,spectra[0].H,ref.E,ref.H),
            'design_plane':compare_outputs(e,h,er,hr,x,x,radii,pin),
            'meaning':'Two-mesh change, not rigorous error bound or independent solver reference'}
    summary={'cases':rows,'mesh_comparison':convergence,'new_FEM_solves_by_this_postprocessor':0,
        'full3D_SOL_model_validated':False,'production_authorized':False,
        'scope':'200nm periodic circular disk; fixed350um plane;50/100nm test disks, not formaleta500/eta1000'}
    write_json(out/'summary.json',summary)
    fig,axes=plt.subplots(1,len(rows),figsize=(6*len(rows),5),squeeze=False,constrained_layout=True)
    for i,(e,h,x) in enumerate(maps):
        im=axes[0,i].imshow(downward_poynting(e,h),origin='lower',extent=[-100,100,-100,100])
        axes[0,i].set(title='Actual3D disk, '+('mesh1' if i==0 else 'mesh0.8'),xlabel='x(nm)',ylabel='y(nm)')
        fig.colorbar(im,ax=axes[0,i],label='Downward W/m2')
    fig.suptitle('Python350um design plane from savedCOMSOL propagating modes; NOT160umSOL')
    fig.savefig(out/'disk_design_plane.png',dpi=150);plt.close(fig)
    (out/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><h1>小圆盘出射传播级与设计面</h1><p>此后处理0新FEM。200nm周期含非零传播级；350μm固定设计面不代表已确认焦点。测试盘直径50/100nm。原全谱失败保留，按传播级输出另报误差，不验证160μm模型。</p><img style="max-width:100%" src="disk_design_plane.png"><p><a href="summary.json">完整输出指标、网格变化、实际照明与功率审计</a></p></html>',encoding='utf8')


if __name__=='__main__':main()
