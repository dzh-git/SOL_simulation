"""Saved VIE vs independent RCWA: outgoing propagating orders and design plane.

The2D maps are y-invariant strip embeddings, never radial160um SOL results.
No FEM, no optimizer and no current-reference acceptance prerequisite.
"""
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
from solopt.comsol_backend.worker import new_run
from solopt.configuration import write_json
from solopt.response_database.store import file_hash
from solopt.coupling.rcwa1d import RCWA1D
from solopt.propagation.observables import DownwardOrders,compare_outputs,complex_field_error,rank_candidates
from solopt.objectives.power import downward_poynting,disk_powers


def axis(count,half=600e-9):return (np.arange(count)+.5)*2*half/count-half


def saved_spectrum(folder,task,pol):
    p=task['config']['physics'];period=json.loads((folder/'prediction_info.json').read_text())['period_m']
    with np.load(folder/'prediction.npz',allow_pickle=False) as f:
        q=2*np.pi*f['orders']/period;x=f['x_m'];i=int(np.argmin(abs(f['z_m']+100e-9)))
        assert abs(f['z_m'][i]+100e-9)<1e-18
        basis=np.exp(1j*q[:,None]*x[None,:])/len(x)
        e=f['E'][i]@basis.T;h=f['H'][i]@basis.T
    return DownwardOrders.from_components(q,np.zeros_like(q),e,h,period,p['wavelength_nm']*1e-9,p['substrate_n'],100e-9)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prototype',required=True);parser.add_argument('--target-depth-um',type=float,default=350.)
    a=parser.parse_args();root=Path(__file__).resolve().parents[1];source=Path(a.prototype).resolve()
    request=json.loads((source/'request.json').read_text(encoding='utf8'))
    frozen=json.loads((source/'frozen_predictions.json').read_text(encoding='utf8'))['sha256']
    task0=request['source_task'];phys=task0['config']['physics'];ng=phys['substrate_n']
    if a.target_depth_um<=.1:parser.error('Target must be deeper than100nm source')
    out=new_run(root/'results','output_observables');print(out,flush=True)
    write_json(out/'request.json',{'prototype':str(source),'target_depth_um':a.target_depth_um,'new_FEM_solves':0,
        'source_request_sha256':file_hash(source/'request.json'),'target_sizes':[64,128,256],
        'reference_harmonics':[321,401],'scope':'y-invariant periodic strips embedded in2D; not radialSOL'})
    started=time.monotonic();records=[];resources=[];plot=[]
    try:
        for pol in request['polarizations']:
            for name,code in zip('ABCD',request['patterns']):
                task=dict(task0,pattern=code);key=pol+'_'+name
                spectra={};hashes={}
                for n,nz in request['levels']:
                    folder=source/f'{pol}_{code}_N{n}_Z{nz}';path=folder/'prediction.npz'
                    digest=file_hash(path)
                    if digest!=frozen[str(path.relative_to(source))]:raise ValueError('Frozen VIE hash mismatch')
                    hashes[f'N{n}_Z{nz}']=digest;spectra[f'N{n}_Z{nz}']=saved_spectrum(folder,task,pol)
                refs={};refpower={}
                for n in (321,401):
                    r=RCWA1D.from_task(task,pol,n);comp=r.order_fields(-100e-9)
                    refs[n]=DownwardOrders.from_components(comp['q_m'],np.zeros(n),comp['E'],comp['H'],r.period_m,
                        r.wavelength_m,r.ng,100e-9);refpower[n]=r.power
                    del r;gc.collect()
                period=refs[401].period_m;pin=phys['incident_n']*abs(phys['amplitude_V_per_m'])**2*period**2/(2*mu_0_c())
                final=spectra['N241_Z128'];ref=refs[401];modal=complex_field_error(final.E,final.H,ref.E,ref.H)
                nzm=(ref.qx!=0)|(ref.qy!=0)
                nonzero=complex_field_error(final.E[:,nzm],final.H[:,nzm],ref.E[:,nzm],ref.H[:,nzm],
                    shared_phase=complex(*modal['shared_phase_real_imag']))
                grids=[];saved={}
                for size in (64,128,256):
                    x=axis(size);e,h=final.fields_at(a.target_depth_um*1e-6,x,x)
                    er,hr=ref.fields_at(a.target_depth_um*1e-6,x,x)
                    grids.append({'target_size':size,**compare_outputs(e,h,er,hr,x,x,[250e-9,500e-9],pin)})
                    saved[size]=(e,h,er,hr)
                x=axis(256);e,h,er,hr=saved[256]
                rc1=refs[321].fields_at(a.target_depth_um*1e-6,x,x)
                rc_change=compare_outputs(*rc1,er,hr,x,x,[250e-9,500e-9],pin)
                representations={}
                for level,s in spectra.items():
                    ee,hh=s.fields_at(a.target_depth_um*1e-6,x,x)
                    representations[level]=compare_outputs(ee,hh,er,hr,x,x,[250e-9,500e-9],pin)
                etas=[v['prediction_disks']['eta'] for v in grids]
                row={'name':key,'pattern':code,'outgoing_complex_modes':modal,'nonzero_outgoing_complex_modes':nonzero,
                    'grids':grids,'RCWA321_to401_outputs':rc_change,'VIE_representation_outputs':representations,
                    'last_grid_eta_absolute_change':np.abs(np.array(etas[-1])-etas[-2]).tolist(),
                    'reference_power':refpower,'prediction_sha256':hashes,
                    'propagating_orders':(ref.qx*period/(2*np.pi)).round().astype(int).tolist(),
                    'outgoing_T_VIE':final.power_W()/pin,'outgoing_T_RCWA':ref.power_W()/pin,
                    'new_FEM_solves':0,'radial_SOL_validation':False}
                records.append(row)
                np.savez_compressed(out/(key+'.npz'),x_m=x,y_m=x,target_depth_m=a.target_depth_um*1e-6,
                    source_depth_m=100e-9,E_VIE=e,H_VIE=h,E_RCWA=er,H_RCWA=hr,
                    qx_m=ref.qx,qy_m=ref.qy,E_orders_VIE=final.E,H_orders_VIE=final.H,
                    E_orders_RCWA=ref.E,H_orders_RCWA=ref.H,
                    source_label='VIE and independent RCWA; not COMSOL; y-invariant strip')
                plot.append((key,downward_poynting(e,h),downward_poynting(er,hr)))
                resources.append([time.monotonic()-started,psutil.Process().memory_info().rss,psutil.virtual_memory().available])
                if resources[-1][1]>2e9 or resources[-1][2]<1.5e9 or time.monotonic()-started>1200:
                    raise RuntimeError('Python resource/time budget exceeded')
                print(key,'image',grids[-1]['power_density_relative_L2'],'eta',etas[-1],flush=True)
        rankings={}
        for pol in request['polarizations']:
            group=[r for r in records if r['name'].startswith(pol+'_')]
            rankings[pol]={}
            for disk,label in enumerate(('eta_500','eta_1000')):
                pred=[{'name':r['name'],'eta':r['grids'][-1]['prediction_disks']['eta'][disk],'error_bound':None} for r in group]
                ref=[{'name':r['name'],'eta':r['grids'][-1]['reference_disks']['eta'][disk],'error_bound':None} for r in group]
                pp,rr=rank_candidates(pred),rank_candidates(ref)
                rankings[pol][label]={'VIE':pp,'RCWA':rr,'same_measured_order':
                    [r['name'] for r in pp['ordered_candidates']]==[r['name'] for r in rr['ordered_candidates']],
                    'certification':'No rigorous error bounds; measured order agreement only'}
        summary={'cases':records,'rankings':rankings,'new_FEM_solves':0,'new_VIE_solves':0,
            'engineering_image_target':.05,'all_images_within_5percent':all(r['grids'][-1]['image_engineering_target_passed'] for r in records),
            'full_TM_current_required_for_this_output_check':False,'full_3D_SOL_model_validated':False,
            'production_authorized':False,'scope':'Fixed350um plane of small2.3um periodic strips, not a focal claim'}
        write_json(out/'summary.json',summary)
        fig,axes=plt.subplots(4,4,figsize=(13,11),constrained_layout=True)
        for i,(key,pred,reference) in enumerate(plot):
            iy=i//2;ix=2*(i%2);maximum=max(pred.max(),reference.max())
            for j,(label,im) in enumerate((('VIE',pred),('RCWA401',reference))):
                ax=axes[iy,ix+j];artist=ax.imshow(im,origin='lower',extent=[-.6,.6,-.6,.6],vmin=0,vmax=maximum)
                ax.set(title=key+' '+label,xlabel='x(um)',ylabel='y(um)');fig.colorbar(artist,ax=ax,label='Downward W/m2')
        fig.suptitle('Design plane350um: y-invariant strips, NOT radialSOL focus',fontsize=14)
        fig.savefig(out/'design_plane.png',dpi=140);plt.close(fig)
        html='''<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{max-width:1250px;margin:30px auto;font:17px/1.6 sans-serif}img{width:100%}td,th{border:1px solid #aaa;padding:7px}table{border-collapse:collapse}</style><h1>输出观测量验收：条带数值对照</h1><p>0新增FEM，复用冻结VIE预测。350μm是固定设计面；图为y不变的条带，不能当160μm方形SOL或已验证焦点。完整内部电流误差保留为诊断。强零阶之外单报非零传播级。</p><img src="design_plane.png"><table><tr><th>样本</th><th>图L2误差</th><th>eta500(VIE/RCWA)</th><th>eta1000(VIE/RCWA)</th><th>RCWA图变化</th></tr>'''
        for r in records:
            f=r['grids'][-1];pe=f['prediction_disks']['eta'];re=f['reference_disks']['eta']
            html+=f"<tr><td>{r['name']}</td><td>{f['power_density_relative_L2']:.5%}</td><td>{pe[0]:.6%}/{re[0]:.6%}</td><td>{pe[1]:.6%}/{re[1]:.6%}</td><td>{r['RCWA321_to401_outputs']['power_density_relative_L2']:.5%}</td></tr>"
        html+='</table><p>全部效率以相同空气入射功率为分母。64/128/256目标网格、VIE频带/轴向表示、独立参考变化、源hash与排序在<a href="summary.json">summary.json</a>。排序一致是已测事实，有限参考变化不构成严格误差界；无界时不认证候选优劣。</p></html>'
        (out/'report.html').write_text(html,encoding='utf8')
    except Exception:
        import traceback
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'new_FEM_solves':0});raise
    finally:
        np.savetxt(out/'resources.csv',resources,delimiter=',',header='seconds,rss_bytes,available_bytes')


def mu_0_c():
    from scipy.constants import mu_0,c
    return mu_0*c


if __name__=='__main__':main()
