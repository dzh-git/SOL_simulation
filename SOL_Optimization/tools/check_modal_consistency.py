"""Offline E/H versus E-only TM and disk spectral-floor diagnostics.

Reads existing dimensional/depth summaries and original plane arrays. Never
imports mph, changes acceptance gates, filters reference data or fits phase.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import write_json
from solopt.comsol_backend.worker import new_run
from solopt.comsol_backend.incident import incident_audit
from solopt.propagation.diagnostics import modal_plane,direct_orders
from solopt.propagation.modal_consistency import tm_electric_split,stable_plane_prediction
from solopt.response_database.store import file_hash
from solopt.coupling.rcwa1d import RCWA1D,Z0


def extraction(path):
    p=Path(path)
    return p/'extraction' if (p/'extraction').is_dir() else p


def read_planes(folder,n):
    folder=extraction(folder);report_path=folder/'case_0/diagnostics.json'
    report=json.loads(report_path.read_text(encoding='utf8'))
    source=folder/f'case_0/planes_n{n}.npz'
    with np.load(source,allow_pickle=False) as f:
        data={k:np.array(f[k]) for k in f.files}
    metadata=json.loads(str(data['metadata_json']))
    if metadata['source_model_sha256']!=report['source_model_sha256']:
        raise ValueError('Saved plane/model identity mismatch')
    return report,data,{'planes':str(source.resolve()),'sha256':file_hash(source),
                        'report':str(report_path.resolve()),'report_sha256':file_hash(report_path),
                        'source_model_sha256':report['source_model_sha256']}


def vector_size(a):
    return np.sqrt(np.sum(abs(a)**2,axis=0))


def mode_row(mode,index):
    iy,ix=index
    return [int(round(mode.qx[iy,ix]*mode.period/(2*np.pi))),
            int(round(mode.qy[iy,ix]*mode.period/(2*np.pi)))]


def ranked_indices(weights,count=16):
    return [np.unravel_index(i,weights.shape) for i in np.argsort(weights.ravel())[-count:][::-1]]


def strip_check(folder,out,inputs):
    rows=[];saved={};history={}
    for n in (64,128):
        report,data,provenance=read_planes(folder,n);inputs.append(provenance)
        cfg=report['source_task']['config'];p=cfg['physics'];period=report['mesh']['width_m']
        wavelength=p['wavelength_nm']*1e-9;amplitude=p['amplitude_V_per_m']
        modes=[modal_plane(f[:3],f[3:],period,wavelength,p['incident_n']) for f in data['air_fields']]
        splits=[tm_electric_split(m) for m in modes]
        nonzero=(modes[0].qx!=0)|(modes[0].qy!=0)
        for zi,(z,f,m,split) in enumerate(zip(data['air_z_nm'],data['air_fields'],modes,splits)):
            audit=incident_audit(f[:3],f[3:],period,wavelength,p['incident_n'],z*1e-9,amplitude)
            ranked=ranked_indices(vector_size(m.down_E)**2*nonzero)
            top=[]
            for idx in ranked:
                order=mode_row(m,idx);iy,ix=idx
                top.append({'order':order,'EH_down_vector_over_E0':float(np.linalg.norm(m.down_E[:,iy,ix])/abs(amplitude)),
                            'Eonly_down_TM_vector_over_E0':float(np.linalg.norm(split['down_E'][:,iy,ix])/abs(amplitude)),
                            'beta_over_k_abs':float(abs(m.beta[iy,ix])*wavelength/(2*np.pi*p['incident_n']))})
            orders=[r['order'] for r in top]
            direct=direct_orders(f,period,orders)
            fft=np.stack([np.r_[m.total_E[:,i,j],m.total_H[:,i,j]] for i,j in ranked])
            delta=direct-fft
            row={'n':n,'z_nm':float(z),'original_full_incident_audit':audit,
                 'Eonly_nonzero_TM_vector_over_E0':float(np.linalg.norm(split['down_E'][:,nonzero])/abs(amplitude)),
                 'EH_minus_Eonly_nonzero_vector_over_E0':float(np.linalg.norm((m.down_E-split['down_E'])[:,nonzero])/abs(amplitude)),
                 'sampled_direct_vs_FFT_E_max_over_E0':float(np.max(abs(delta[:,:3]))/abs(amplitude)),
                 'sampled_direct_vs_FFT_H_max_A_per_m':float(np.max(abs(delta[:,3:]))),
                 'largest_EH_incoming_orders':top}
            rows.append(row)
        for label,coeff in [('EH_down_E',np.array([m.down_E for m in modes])),
                            ('EH_up_E',np.array([m.up_E for m in modes])),
                            ('Eonly_down_TM',np.array([s['down_E'] for s in splits])),
                            ('Eonly_up_TM',np.array([s['up_E'] for s in splits]))]:
            direction='down' if 'down' in label else 'up'
            test=stable_plane_prediction(coeff,modes[0].beta,data['air_z_nm']*1e-9,direction)
            history[f'n{n}_{label}']={'source_z_nm':float(data['air_z_nm'][test['source_index']]),
                'z_nm':data['air_z_nm'].tolist(),
                'nonzero_vector_residual_over_E0':[float(np.linalg.norm(r[:,nonzero])/abs(amplitude)) for r in test['residual']]}
            saved[f'n{n}_{label}']=coeff;saved[f'n{n}_{label}_stable_residual']=test['residual']
        saved[f'n{n}_total_E']=np.array([m.total_E for m in modes])
        saved[f'n{n}_total_H']=np.array([m.total_H for m in modes])
        saved[f'n{n}_qx']=modes[0].qx;saved[f'n{n}_qy']=modes[0].qy;saved[f'n{n}_beta']=modes[0].beta
        saved[f'n{n}_air_z_nm']=data['air_z_nm']
    np.savez_compressed(out/'strip_modes.npz',**saved,
        metadata_json=json.dumps({'source':'diagnostic Fourier transforms of retained COMSOL total E/H',
            'inputs':inputs.copy(),'Eonly_scope':'nonzero TM only; not a full source acceptance'}))
    return {'planes':rows,'stable_plane_predictions':history,'source_task':report['source_task'],
            'period_m':period,'source_model_sha256':report['source_model_sha256']}


def disk_check(folder,out,inputs):
    report,data,provenance=read_planes(folder,64);inputs.append(provenance)
    cfg=report['source_task']['config'];p=cfg['physics'];width=report['mesh']['width_m']
    modes=[modal_plane(f[:3],f[3:],width,p['wavelength_nm']*1e-9,
                       complex(p['substrate_n'],-p['substrate_kappa'])) for f in data['fields']]
    mask=~modes[0].propagating;rows=[]
    total=np.array([m.total_E for m in modes]);norm0=float(np.linalg.norm(total[0]))
    for d,m in zip(data['depths_nm'],modes):
        energy=vector_size(m.total_E)**2
        rows.append({'depth_nm':float(d),'evanescent_E_norm_over_total':float(np.sqrt(energy[mask].sum()/energy.sum())),
                     'evanescent_E_component_norm_over_total':(np.sqrt(np.sum(abs(m.total_E[:,mask])**2,axis=1)/energy.sum())).tolist(),
                     'top_orders':[{'order':mode_row(m,idx),'E_norm_over_total':float(np.sqrt(energy[idx]/energy.sum()))}
                                   for idx in ranked_indices(energy*mask)]})
    bottom=cfg['comsol']['substrate_depth_nm'];saved={'depths_nm':data['depths_nm'],'total_E':total,
        'total_H':np.array([m.total_H for m in modes]),'qx':modes[0].qx,'qy':modes[0].qy,'beta':modes[0].beta}
    consistency={}
    for label,coeff,direction in [('total_as_down',total,'down'),
             ('EH_down',np.array([m.down_E for m in modes]),'down'),
             ('EH_up',np.array([m.up_E for m in modes]),'up')]:
        test=stable_plane_prediction(coeff,modes[0].beta,-data['depths_nm']*1e-9,direction)
        saved[label+'_stable_residual']=test['residual']
        consistency[label]={'source_depth_nm':float(data['depths_nm'][test['source_index']]),
                           'nonzero_residual_over_shallow_total_E':[float(np.linalg.norm(r[:,mask])/norm0) for r in test['residual']]}
    # Retain per-order complex residuals, not only aggregate fractions.
    np.savez_compressed(out/f'disk_{int(bottom)}nm_modes.npz',**saved)
    minimum_alpha=float(np.min(-modes[0].beta[mask].imag))
    return {'bottom_nm':bottom,'period_m':width,'source_model_sha256':report['source_model_sha256'],
            'planes':rows,'stable_plane_predictions':consistency,
            'slowest_evanescent_decay_length_nm':1e9/minimum_alpha,
            'slowest_one_way_amplitude_factor_100_to900nm':float(np.exp(-minimum_alpha*800e-9)),
            'limitation':'Automatic tetra remesh; no fixed-interface-mesh boundary isolation. Full source/propagation gates unchanged.'}


def synthetic_controls(task,out):
    solver=RCWA1D.from_task(task,'TM',161);rows=[];saved={}
    for n in (64,128):
        x=(np.arange(n)+.5)*solver.period_m/n-solver.period_m/2
        e,h=solver.fields(x,225e-9)
        e=np.repeat(e[:,None,:],n,axis=1);h=np.repeat(h[:,None,:],n,axis=1)
        for label in ('RCWA_original','synthetic_H48_cosine','synthetic_Maxwell_down_evanescent'):
            ee=e.copy();hh=h.copy()
            if label=='synthetic_H48_cosine':
                hh[1]+=.0002*solver.amplitude/Z0*np.cos(2*np.pi*48*x/solver.period_m)[None,:]
            elif label=='synthetic_Maxwell_down_evanescent':
                q=2*np.pi/solver.period_m;k=solver.k0;beta=-1j*np.sqrt(q*q-k*k)
                v=.001*solver.amplitude*np.exp(-1j*q*x)[None,:]
                ee[0]+=v;ee[2]+=q/beta*v;hh[1]+=-k/(Z0*beta)*v
            m=modal_plane(ee,hh,solver.period_m,solver.wavelength_m,solver.na)
            split=tm_electric_split(m)
            audit=incident_audit(ee,hh,solver.period_m,solver.wavelength_m,solver.na,225e-9,solver.amplitude)
            rows.append({'label':label,'n':n,'EH_full_incoming_over_E0':audit['incoming_fixed_scale_field_error'],
                         'Eonly_nonzero_TM_over_E0':float(np.linalg.norm(split['down_E'])/abs(solver.amplitude))})
            saved[f'{label}_n{n}_E']=ee;saved[f'{label}_n{n}_H']=hh
    np.savez_compressed(out/'independent_synthetic_controls.npz',**saved,
        metadata_json=json.dumps({'source':'Independent RCWA plus explicitly synthetic perturbations. NOT COMSOL.'}))
    return rows


def native_check(folder,strip_folder,out,inputs):
    folder=Path(folder);path=folder/'projection.npz'
    request=json.loads((folder/'request.json').read_text(encoding='utf8'))
    report,data,provenance=read_planes(strip_folder,128)
    with np.load(path,allow_pickle=False) as a:
        raw={k:np.array(a[k]) for k in ('orders','coefficients','plane_z_nm','integration_order')}
        if json.loads(str(a['metadata_json']))['source_model_sha256']!=provenance['source_model_sha256']:
            raise ValueError('Native/sample model mismatch')
    if np.any(raw['orders'][:,1]!=0):raise ValueError('This comparison is for the y-invariant TM strip')
    inputs.append({'native_projection':str(path.resolve()),'sha256':file_hash(path),
                   'request_sha256':file_hash(folder/'request.json')})
    cfg=request['source_task']['config'];width=report['mesh']['width_m']
    recorded_width=request.get('source_width_m',width)
    if not np.isclose(recorded_width,width,rtol=1e-12,atol=0):
        raise ValueError('Native/sample physical cell width mismatch')
    p=cfg['physics'];k0=2*np.pi/(p['wavelength_nm']*1e-9);na=p['incident_n'];E0=abs(p['amplitude_V_per_m'])
    q=2*np.pi*raw['orders'][:,0]/width;beta=np.sqrt((k0*na)**2-q*q+0j);beta=np.where(beta.imag>0,-beta,beta)
    selected=[];native_coeff=[];zvalues=sorted(set(raw['plane_z_nm']))
    for z in zvalues:
        ids=np.where(raw['plane_z_nm']==z)[0];ids=ids[np.argsort(raw['integration_order'][ids])]
        f=raw['coefficients'][ids[-1]];native_coeff.append(f)
        ex_eh=.5*(f[:,0]-Z0*beta/(k0*na**2)*f[:,4])
        ex_e=np.zeros_like(ex_eh);np.divide(beta*f[:,2],q,out=ex_e,where=q!=0);ex_e=.5*(f[:,0]+ex_e)
        eh=np.array([ex_eh,np.zeros_like(ex_eh),q/beta*ex_eh])
        ee=np.array([ex_e,np.zeros_like(ex_e),q/beta*ex_e]);nz=q!=0
        sample=data['air_fields'][list(data['air_z_nm']).index(z)]
        projected=direct_orders(sample,width,raw['orders'])
        selected.append({'z_nm':float(z),'integration_orders':raw['integration_order'][ids].tolist(),
            'quadrature_E_max_change_over_E0':[float(np.max(abs(raw['coefficients'][i,:,:3]-f[:,:3]))/E0) for i in ids[:-1]],
            'quadrature_Z0H_max_change_over_E0':[float(Z0*np.max(abs(raw['coefficients'][i,:,3:]-f[:,3:]))/E0) for i in ids[:-1]],
            'selected_nonzero_EH_down_vector_over_E0':float(np.linalg.norm(eh[:,nz])/E0),
            'selected_nonzero_Eonly_TM_down_vector_over_E0':float(np.linalg.norm(ee[:,nz])/E0),
            'sample128_vs_native_E_max_over_E0':float(np.max(abs(projected[:,:3]-f[:,:3]))/E0),
            'sample128_vs_native_Z0H_max_over_E0':float(Z0*np.max(abs(projected[:,3:]-f[:,3:]))/E0)})
    native_coeff=np.array(native_coeff)
    # Compare total Ex/Ez/Z0Hy in each selected nonzero order in the outgoing (up) direction.
    nonzero=q!=0
    history=stable_plane_prediction(native_coeff[:,nonzero,:].transpose(0,2,1),beta[nonzero],np.array(zvalues)*1e-9,'up')
    np.savez_compressed(out/'native_selected_consistency.npz',orders=raw['orders'],plane_z_nm=zvalues,
        native_coefficients=native_coeff,upward_nonzero_orders=raw['orders'][nonzero],
        upward_nonzero_total_one_way_residual=history['residual'])
    return {'rows':selected,'orders':raw['orders'].tolist(),'period_m':width,
        'scope':'Selected orders only; NOT a converged full-spectrum source audit. Quadrature convergence does not imply FEM convergence.',
        'original_model_integrity':json.loads((folder/'model_integrity.json').read_text(encoding='utf8'))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',required=True,help='Existing dimensional_depth summary.json')
    parser.add_argument('--output-root',default='results')
    parser.add_argument('--native-projection',help='Saved project_saved_modes.py result directory')
    args=parser.parse_args();source=Path(args.summary).resolve()
    summary=json.loads(source.read_text(encoding='utf8'))
    out=new_run(Path(args.output_root).resolve(),'modal_consistency');inputs=[]
    # Summary paths were recorded relative to project root. Accept relocated packages.
    project=Path(__file__).resolve().parents[1]
    def local(path):
        p=Path(path)
        return p if p.is_absolute() else project/p
    strip=strip_check(local(summary['strip3d_directory']),out,inputs)
    disks=[disk_check(local(p),out,inputs) for p in summary['disk_directories']]
    planar_report=json.loads((extraction(local(summary['strip2d_directory']))/'case_0/diagnostics.json').read_text(encoding='utf8'))
    controls=synthetic_controls(planar_report['source_task'],out)
    native=native_check(args.native_projection,local(summary['strip3d_directory']),out,inputs) if args.native_projection else None
    result={'source':'Retained COMSOL complex plane arrays; no new FEM solves','inputs':inputs,
        'source_summary_sha256':file_hash(source),'source_summary':str(source),
        'strip':strip,'disks':disks,'production_authorized':False,'full_benchmark_accepted':False,
        'independent_synthetic_controls':controls,'native_selected_projection':native,
        'scope':'E-only split is nonzero TM diagnostic; original E/H full-spectrum gate remains authoritative.'}
    write_json(out/'summary.json',result)
    fig,axes=plt.subplots(1,3,figsize=(16,4.5),constrained_layout=True)
    for n in (64,128):
        r=[r for r in strip['planes'] if r['n']==n]
        axes[0].plot([x['z_nm'] for x in r],[100*x['original_full_incident_audit']['incoming_fixed_scale_field_error'] for x in r],'-o',label=f'E/H n={n}')
        axes[0].plot([x['z_nm'] for x in r],[100*x['Eonly_nonzero_TM_vector_over_E0'] for x in r],'--s',label=f'E-only TM n={n}')
    axes[0].axhline(.5,color='k',ls=':',label='Original gate 0.5%')
    axes[0].set(xlabel='Air z (nm)',ylabel='Vector RMS / incident E (%)',yscale='log',title='Same retained fields, different consistency checks');axes[0].legend(fontsize=8)
    for d in disks:
        axes[1].plot([r['depth_nm'] for r in d['planes']],[100*r['evanescent_E_norm_over_total'] for r in d['planes']],'-o',label=f"Bottom {d['bottom_nm']:g} nm")
    axes[1].set(xlabel='Substrate depth (nm)',ylabel='Nonzero E norm / total E (%)',yscale='log',title='Disk spectral floor persists');axes[1].legend(fontsize=8)
    d=disks[-1];r=d['planes'][-2];orders=r['top_orders'][:8]
    axes[2].bar([str(x['order']) for x in orders],[100*x['E_norm_over_total'] for x in orders])
    axes[2].tick_params(axis='x',labelrotation=65,labelsize=8)
    axes[2].set(ylabel='Order E norm / total E (%)',title=f"Disk at depth {r['depth_nm']:g} nm")
    fig.savefig(out/'diagnostics.png',dpi=160);plt.close(fig)
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>模态一致性诊断</title>
<style>body{font:17px sans-serif;max-width:1300px;margin:35px auto;line-height:1.7}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:7px}</style>
<h1>同一保存场的模态一致性诊断</h1><p>本轮不新增有限元求解。非零TM纯E分解仅用于定位E/H不一致，不替代完整源审计；0.5%门槛不变。</p><img src="diagnostics.png">
<table><tr><th>网格</th><th>空气z/nm</th><th>原完整E/H入射误差</th><th>纯E非零TM残差</th></tr>'''
    for r in strip['planes']:
        html+=f"<tr><td>{r['n']}</td><td>{r['z_nm']:g}</td><td>{r['original_full_incident_audit']['incoming_fixed_scale_field_error']:.4%}</td><td>{r['Eonly_nonzero_TM_vector_over_E0']:.4%}</td></tr>"
    html+='''</table><p>主要阶、完整复系数、沿衰减方向的多面预测残差及hash见<a href="summary.json">summary.json</a>与NPZ。采样点直接求和对FFT只检查数组投影，不能代替COMSOL面内积分。圆盘多阶平台不随理论指数衰减；仍需固定近界面网格及高内存机器参考。</p><p>局部模型、正式优化及350μm焦点仍未验收。</p></html>'''
    (out/'report.html').write_text(html,encoding='utf8')
    print(out,flush=True)


if __name__=='__main__':main()
