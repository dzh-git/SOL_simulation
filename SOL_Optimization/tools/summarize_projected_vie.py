"""Strict identity audit and zero-solve report of a saved projected campaign."""
from pathlib import Path
import argparse,copy,json,sys
import numpy as np
from scipy.constants import c,mu_0
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def validate_comparison(a,sa,fa,b,sb,fb):
    def identity(req):
        cfg=copy.deepcopy(req['config']);cfg['geometry']['binary_pattern']=req['pattern']
        return {k:cfg[k]for k in('physics','geometry','target','propagation','si')}|{'nz':req['nz']}
    if identity(a)!=identity(b):raise ValueError('Saved prediction physics/geometry/target identity mismatch')
    for req,s,f in((a,sa,fa),(b,sb,fb)):
        cfg=req['config'];p=cfg['physics'];si=cfg['si']
        pin=p['incident_n']*abs(p['amplitude_V_per_m'])**2*si['period_m']**2/(2*mu_0*c)
        if not np.isclose(s['power']['incident_power_W'],pin,rtol=1e-12,atol=0):raise ValueError('Saved incident power mismatch')
        if not np.isclose(float(f['source_depth_m']),si['extraction_depth_m'],rtol=0,atol=1e-18)or not np.isclose(float(f['target_depth_m']),si['focal_depth_m'],rtol=0,atol=1e-18):
            raise ValueError('Actual saved plane mismatch')
    for name in('qx','qy'):
        if np.shape(fa[name])!=np.shape(fb[name])or not np.allclose(fa[name],fb[name],rtol=0,atol=1e-6):raise ValueError('Saved diffraction orders mismatch')
    if not np.array_equal(fa['x_m'],fb['x_m']):raise ValueError('Actual target grid mismatch')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--campaign',required=True);a=parser.parse_args()
    root=Path(__file__).resolve().parents[1];source=Path(a.campaign).resolve()
    from solopt.comsol_backend.worker import new_run
    from solopt.configuration import write_json
    from solopt.response_database.store import file_hash
    from solopt.propagation.observables import compare_outputs,complex_field_error
    local=lambda path:(root/'results'/Path(path).name)if(root/'results'/Path(path).name).is_dir()else Path(path)
    data=json.loads((source/'summary.json').read_text());reference=local(data['reference_directory'])
    cases=data['cases'];comparisons={};audit=[]
    def load(folder):
        with np.load(folder/'prediction.npz',allow_pickle=False)as f:arrays={k:f[k]for k in f.files if k!='P'}
        return json.loads((folder/'request.json').read_text()),json.loads((folder/'summary.json').read_text()),arrays
    pairs=[(v+'96_vs_saved8',source/(v+'96_equivalence'),reference/(v+'_basis8'))for v in'ABC']
    for n in(10,20,30):
        name='A128_restart'+str(n)
        if'summary'in cases.get(name,{}):pairs.append((name,source/name,source/'A128_expanded_control'))
    for label,name,ref in [('A128_warm_vs_control','A128_warm96',source/'A128_expanded_control'),
            ('B128_vs_saved','B128_selected',reference/'B_128'),('A4p6_192_vs_saved','A4p6_192',reference/'A_4p6_192')]:
        if'summary'in cases.get(name,{}):pairs.append((label,source/name,ref))
    if'summary'in cases.get('A4p6_256_warm192',{}):pairs.append(('A4p6_192_to256',source/'A4p6_192',source/'A4p6_256_warm192'))
    for label,pred,ref in pairs:
        req,s,f=load(pred);rr,sr,fr=load(ref);validate_comparison(req,s,f,rr,sr,fr)
        metrics={'outgoing':complex_field_error(f['E_orders'],f['H_orders'],fr['E_orders'],fr['H_orders']),
            'design_plane':compare_outputs(f['E'],f['H'],fr['E'],fr['H'],fr['x_m'],fr['x_m'],req['config']['si']['disk_radii_m'],sr['power']['incident_power_W'])}
        comparisons[label]=metrics
        audit.append({'label':label,'prediction_sha256':file_hash(pred/'prediction.npz'),'reference_sha256':file_hash(ref/'prediction.npz'),'identity_checked':True})
    out=new_run(root/'results','projected_summary');print(out,flush=True)
    summary={'campaign':str(source),'campaign_summary_sha256':file_hash(source/'summary.json'),'cases':cases,
        'comparisons':comparisons,'identity_audits':audit,'selected_restart':data.get('selected_restart'),
        'A128_same_restart_measured_speedup':data.get('A128_same_restart_measured_speedup'),
        'new_FEM_solves':0,'new_VIE_solves':0,'full160um_SOL_validated':False,'production_authorized':False}
    write_json(out/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[(k,v)for k,v in cases.items()if'summary'in v]
    fig,axes=plt.subplots(1,2,figsize=(14,6),constrained_layout=True)
    names=[k for k,v in rows];axes[0].barh(names,[v['execution']['wall_seconds']for k,v in rows])
    axes[1].barh(names,[v['execution']['sampled_peak_rss_bytes']/1e6 for k,v in rows])
    axes[0].set(xlabel='End-to-end seconds',title='Serial measured time');axes[1].set(xlabel='Sampled MB (decimal)',title='Worker process-tree working set')
    fig.suptitle('Projected coefficient workflow:0newFEM, no160um device solve')
    fig.savefig(out/'resources.png',dpi=145);plt.close(fig)
    figure_cases=['A128_expanded_control','A128_restart30']
    if'A4p6_256_warm192'in cases and'summary'in cases['A4p6_256_warm192']:figure_cases+=['A4p6_192','A4p6_256_warm192']
    fig,axes=plt.subplots(1,len(figure_cases),figsize=(5*len(figure_cases),4.8),constrained_layout=True)
    for ax,name in zip(np.ravel(axes),figure_cases):
        _,_,f=load(source/name);flux=-.5*np.real(f['E'][0]*f['H'][1].conj()-f['E'][1]*f['H'][0].conj())
        im=ax.imshow(flux,origin='lower',extent=[-.6,.6,-.6,.6]);ax.set(title=name,xlabel='x(um)',ylabel='y(um)');fig.colorbar(im,ax=ax,label='DownwardW/m2')
    fig.suptitle('Fixed350um design plane: small radial cells, not a designed160umSOL')
    fig.savefig(out/'design_planes.png',dpi=145);plt.close(fig)
    lines=['# 直接投影求解：实测结果','',
        '本轮0新增FEM；RHS、Krylov、流式完整残差和出射谱直接使用轴向基系数。旧expanded模式保留作同一离散的参考。所有功率用真实E/H及固定Pin，未求解160μm结构。','',
        '| 工况 | 模式/重启 | 迭代 | 单次response秒 | GMRES秒 | 完整残差诊断秒 | 导出秒 | 总wall秒 | 采样峰值MB |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,row in cases.items():
        ex=row['execution']
        if'summary'not in row:lines.append(f"| {name} | {ex['aborted']} | 未完成 | | | | | {ex['wall_seconds']:.3f} | {ex['sampled_peak_rss_bytes']/1e6:.2f} |");continue
        info=row['summary']['solve_info']
        iteration=f"{info['iteration_seconds']:.3f}"if'iteration_seconds'in info else f"{info['seconds']:.3f}（含诊断）"
        diagnostic=f"{info['full_residual_seconds']:.3f}"if'full_residual_seconds'in info else'未单列'
        lines.append(f"| {name} | {info['execution']}/{info['gmres_restart']} | {info['iterations']} | {info['mean_response_seconds']:.6f} | {iteration} | {diagnostic} | {info['radiation_seconds']:.3f} | {ex['wall_seconds']:.3f} | {ex['sampled_peak_rss_bytes']/1e6:.2f} |")
    lines+=['','expanded的GMRES秒栏含原残差诊断，未单独分离；projected分别记录。总wall含构造、求解、后处理、压缩存储和子进程开销。峰值为0.1秒采样的进程树工作集；不是操作系统精确峰值。A96保留与旧参考相同column预条件，不能与其它diagonal工况混称单变量速度。','',
        '| 对照 | 出射复E/H原始相对差 | 350μm图L2变化 | eta500/1000绝对变化（百分点） |','|---|---:|---:|---:|']
    for name,m in comparisons.items():lines.append(f"| {name} | {m['outgoing']['raw_relative_L2']:.6g} | {m['design_plane']['power_density_relative_L2']:.6%} | {m['design_plane']['eta_absolute_errors_percentage_points']} |")
    lines+=['','| 工况 | R / T (%) | 闭合残差/Pin (%) | eta500 / eta1000 (%) |','|---|---:|---:|---:|']
    for name,row in rows:
        power=row['summary']['power'];eta=row['summary']['disk_metrics']['eta']
        lines.append(f"| {name} | {100*power['R']:.6f} / {100*power['T']:.6f} | {100*power['closed_balance']:.6f} | {100*eta[0]:.6f} / {100*eta[1]:.6f} |")
    lines+=['','周期侧面配对净流量解析为0；配置κ=0，吸收解析为0。来源与完整逐例E/H功率审计保存在summary；能量闭合不替代复场或输出精度。']
    lines+=['',f"相同restart30的新鲜A128控制实测加速比：{summary['A128_same_restart_measured_speedup']}；本轮按已测耗时选择restart={summary['selected_restart']}。这不是对其他尺寸/编码的普遍保证。",'',
        '同网格等价不代表160μm物理验收。4.6μm192→256属于自收敛，不能当独立参考误差界；没有有效焦区扫描，不报告焦点/FWHM。全部身份/真实源面/目标面/Pin及衍射级已复核，原数据与失败保留。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    from html import escape
    html='<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{max-width:1450px;margin:30px auto;font:16px/1.65 sans-serif}table{border-collapse:collapse}td{border:1px solid #aaa;padding:6px}img{width:100%}</style><h1>直接投影与重启长度实测</h1><img src="resources.png"><img src="design_planes.png">'
    table=False
    for line in lines:
        if line.startswith('|'):
            if set(line.replace('|','').replace('-','').replace(':','').strip())==set():continue
            if not table:html+='<table>';table=True
            html+='<tr>'+''.join('<td>'+escape(v.strip())+'</td>'for v in line.strip('|').split('|'))+'</tr>'
        else:
            if table:html+='</table>';table=False
            if line.strip():html+='<p>'+escape(line)+'</p>'
    (out/'report.html').write_text(html+'<p><a href="summary.json">完整数据和身份审计</a></p></html>',encoding='utf8')


if __name__=='__main__':main()
