"""Render preserved recursive-kernel/compression/CZT evidence, without solves."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in('equivalence','compression','spectrum'):parser.add_argument('--'+name,required=True)
    a=parser.parse_args();root=Path(__file__).resolve().parents[1]
    sources={k:Path(getattr(a,k)).resolve()for k in('equivalence','compression','spectrum')}
    eq,comp,spec=[json.loads((sources[k]/'summary.json').read_text(encoding='utf8'))for k in('equivalence','compression','spectrum')]
    out=new_run(root/'results','recursive_vie_summary');print(out,flush=True)
    equivalence=[]
    for row in eq['cases']:
        measured={}
        for label in('dense','recursive'):
            s=row[label+'_summary']['solve_info'];ex=row[label+'_execution']
            measured[label]={'kernel_bytes':s['axial_kernel_storage_bytes'],'sampled_peak_rss_bytes':ex['sampled_peak_rss_bytes'],
                'total_wall_seconds':ex['wall_seconds'],'iterations':s['iterations'],'mean_response_seconds':s['mean_response_seconds'],
                'mean_iteration_seconds':row[label+'_summary'].get('mean_iteration_wall_seconds'),
                'measurement_scope':ex.get('rss_scope','workerPID RSS; no FEM/solver children')}
        equivalence.append({'case':row['case'],'raw_complex_output_relative':row['outgoing_fields']['raw_relative_L2'],
            'design_image_relative':row['design_plane']['power_density_relative_L2'],'measurements':measured})
    rank=int(comp.get('selected_axial_rank',24));rankings={}
    selected_variant='basis'+str(rank)if rank<24 else'mirror24'
    for disk,name in enumerate(('eta500','eta1000')):
        orders={}
        for variant in set(('mirror24',selected_variant)):
            values=[]
            for code in'ABC':
                key=code+'_'+variant
                if key not in comp['cases'] or'summary'not in comp['cases'][key]:continue
                values.append((code,comp['cases'][key]['summary']['disk_metrics']['eta'][disk]))
            orders[variant]=sorted(values,key=lambda v:v[1],reverse=True)
        rankings[name]={'ordered_values':orders,'same_measured_order':len(orders['mirror24'])==3 and
            [v[0]for v in orders['mirror24']]==[v[0]for v in orders[selected_variant]],
            'certified_order':False,'note':'Empirical output comparison; no rigorouserrorbounds'}
    summary={'sources':{k:{'directory':str(v),'sha256':file_hash(v/'summary.json')}for k,v in sources.items()},
        'equivalence':equivalence,'selected_axial_rank':rank,'compression_comparisons':comp['comparisons'],
        'compressed_cases':comp['cases'],'measured_rankings':rankings,'analytic_spectrum':spec,
        'new_FEM_solves':0,'new_VIE_solves_by_this_postprocessor':0,
        'full160um_structure_solved':False,'full160um_SOL_validated':False,'production_authorized':False,
        'remaining_scale_limit':'Current reduced-Krylov action still expands the full physical axial grid; projected/streamed action or radial/edge basis needed before160um'}
    write_json(out/'summary.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    x=np.arange(len(equivalence))
    for offset,label in[(-.18,'dense'),(.18,'recursive')]:
        axes[0].bar(x+offset,[r['measurements'][label]['sampled_peak_rss_bytes']/1e6 for r in equivalence],.36,label=label)
        axes[1].bar(x+offset,[r['measurements'][label]['total_wall_seconds']for r in equivalence],.36,label=label)
    for ax in axes:ax.set_xticks(x,[r['case']for r in equivalence]);ax.legend()
    axes[0].set(title='Sampled worker memory',ylabel='MB(decimal)');axes[1].set(title='End-to-end wall time',ylabel='seconds')
    fig.suptitle('Same-grid dense vs recursive: numerical equivalence, no universal speedup claim')
    fig.savefig(out/'kernel_resources.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,9),constrained_layout=True)
    for i,(code,n)in enumerate([('A',96),('A',128),('B',96),('B',128)]):
        key=code+'_128'if n==128 else code+('_basis'+str(rank)if rank<24 else'_mirror24')
        row=comp['cases'].get(key)
        if not row or'summary'not in row:axes.flat[i].text(.1,.5,key+' not completed');continue
        path=sources['compression']/row['directory']/'prediction.npz'
        with np.load(path,allow_pickle=False)as f:e,h=f['E'],f['H'];flux=-.5*np.real(e[0]*h[1].conj()-e[1]*h[0].conj())
        image=axes.flat[i].imshow(flux,origin='lower',extent=[-.6,.6,-.6,.6])
        axes.flat[i].set(title=f'{code},xy{n},axialrank{rank}',xlabel='x(um)',ylabel='y(um)');fig.colorbar(image,ax=axes.flat[i],label='DownwardW/m2')
    fig.suptitle('2.3um radial periodic models at350um; not160umSOL')
    fig.savefig(out/'refined_design_planes.png',dpi=145);plt.close(fig)
    html='<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{max-width:1250px;margin:30px auto;font:17px/1.7 sans-serif}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:7px}</style><h1>递推核、未知量压缩与大周期传播</h1><p>本轮0新增FEM；旧模型和失败完整保留。递推是同一轴向离散的等价变换，材料裁剪等价；镜像兼容Nyquist处理属于明确的离散选项，单列变化；轴向降阶另测输出误差。160μm仅解析构造复谱测试，尚未计算真实1132位器件。</p><img src="kernel_resources.png"><table><tr><th>同网格工况</th><th>复出射raw误差</th><th>图误差</th><th>dense/recursive采样峰值MB</th><th>wall seconds</th></tr>'
    for row in equivalence:
        d,r=row['measurements']['dense'],row['measurements']['recursive']
        html+=f"<tr><td>{row['case']}</td><td>{row['raw_complex_output_relative']:.3g}</td><td>{row['design_image_relative']:.3g}</td><td>{d['sampled_peak_rss_bytes']/1e6:.1f}/{r['sampled_peak_rss_bytes']/1e6:.1f}</td><td>{d['total_wall_seconds']:.2f}/{r['total_wall_seconds']:.2f}</td></tr>"
    html+='</table><h2>输出精度变化</h2><table><tr><th>比较</th><th>图L2变化</th><th>eta500/1000绝对误差（百分点）</th></tr>'
    for label,value in comp['comparisons'].items():
        if'design_plane'not in value:continue
        m=value['design_plane'];html+=f"<tr><td>{label}</td><td>{m['power_density_relative_L2']:.6%}</td><td>{m['eta_absolute_errors_percentage_points']}</td></tr>"
    html+='</table><img src="refined_design_planes.png"><h2>压缩与放大实测</h2><table><tr><th>工况</th><th>预条件</th><th>未知量</th><th>迭代</th><th>秒</th><th>采样峰值MB</th><th>eta500/1000 (%)</th></tr>'
    for name,row in comp['cases'].items():
        ex=row['execution'];s=row.get('summary')
        if s:
            info=s['solve_info'];eta=s['disk_metrics']['eta']
            html+=f"<tr><td>{name}</td><td>{info['preconditioner']}</td><td>{info['unknowns']}</td><td>{info['iterations']}</td><td>{ex['wall_seconds']:.2f}</td><td>{ex['sampled_peak_rss_bytes']/1e6:.2f}</td><td>{eta[0]*100:.6f}/{eta[1]*100:.6f}</td></tr>"
        else:
            html+=f"<tr><td>{name}</td><td colspan='6'>未完成；{ex['aborted']}，{ex['wall_seconds']:.2f}秒，采样峰值{ex['sampled_peak_rss_bytes']/1e6:.2f}MB。原日志保留。</td></tr>"
    html+='</table><p>复用工况保留原预条件和实际耗时，不与新对角预条件结果混称同配置。单次响应和迭代平均耗时见summary；采样峰值不是操作系统精确峰值。8基只验证输出，不宣称完整电流误差等于迭代残差。未知严格误差界时，仅报告实测排序。</p><h2>解析160μm谱</h2><p>从整数级填谱、相同源深度和物理原点CZT到350μm，与直接解析平面波叠加及Bessel圆盘积分对照；它不是COMSOL或真实SOL结果。</p><table><tr><th>目标网格</th><th>CZT秒</th><th>复E/H相对差</th><th>eta500/1000绝对误差（百分点）</th></tr>'
    for row in spec['records']:
        errors=[100*v for v in row['eta_absolute_error_vs_Bessel']]
        html+=f"<tr><td>{row['target_size']}</td><td>{row['CZT_seconds']:.3f}</td><td>{row['E_vs_direct_relative']:.3g}/{row['H_vs_direct_relative']:.3g}</td><td>{errors}</td></tr>"
    html+='</table><p>真实160μm结构仍未求解。当前算子仍展开完整物理轴向工作区，降低Krylov未知量不能消除该内存。下一步须直接投影/流式应用轴向算子，或验证径向环带基与方边/角部自由度。</p><p><a href="summary.json">完整指标、峰值/迭代时间、来源hash和作用范围</a></p></html>'
    (out/'report.html').write_text(html,encoding='utf8')


if __name__=='__main__':main()
