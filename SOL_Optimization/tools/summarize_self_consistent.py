"""Render bounded self-consistent strip / real 2D TE results without solving."""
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
from solopt.response_database.store import file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prototype',required=True)
    parser.add_argument('--te-flat',required=True);parser.add_argument('--te-strip',required=True)
    args=parser.parse_args();proto=Path(args.prototype).resolve()
    path=proto/'summary.json';summary=json.loads(path.read_text(encoding='utf8'))
    tepaths=[Path(args.te_flat).resolve()/'diagnostics.json',Path(args.te_strip).resolve()/'diagnostics.json']
    te=[json.loads(p.read_text(encoding='utf8')) for p in tepaths]
    root=Path(__file__).resolve().parents[1];out=new_run(root/'results','self_consistent_te_summary')
    predictions=json.loads((proto/'predictions.json').read_text(encoding='utf8'))
    resources=np.loadtxt(proto/'resources.csv',delimiter=',',skiprows=1)
    final=[]
    for row in summary['final_comparisons']:
        record=next(v for v in predictions if v['name']==row['name'])
        metrics={k:max(m['metrics'][k] for m in row['planes']) for k in row['planes'][0]['metrics']}
        final.append({'pattern':row['pattern'],'polarization':row['polarization'],'metrics':metrics,
            'R_T_absolute_errors_over_Pin':row['power_absolute_errors_over_Pin'],
            'power':record['power'],'solver_relative_residual':record['solve_info']['relative_residual'],
            'passed':row['prototype_stage_passed']})
    te_rows=[]
    for report,p in zip(te,tepaths):
        record={'pattern':report['pattern'],'passed':report['passed'],'source_model_sha256':report['source_model_sha256'],
            'source_field_max':max(v['incoming_fixed_scale_field_error'] for g in report['grids'] for v in g['source_checks']),
            'E_reference_max':max(v['E_relative_L2'] for g in report['grids'] for v in g['reference_checks']),
            'H_reference_max':max(v['H_relative_L2'] for g in report['grids'] for v in g['reference_checks']),
            'balance':report['power']['balance_relative'],'R':report['power']['reflection'],'T':report['power']['transmission'],
            'original_report':str(p),'original_report_sha256':file_hash(p)}
        te_rows.append(record)
    combined={'source':'Input-only Python VIE predictions plus independently labeled RCWA references and two actual COMSOL2D TE solves',
        'prototype_source':str(proto),'prototype_summary_sha256':file_hash(path),'prototype_stage_passed':summary['prototype_stage_passed'],
        'final_cases':final,'TE_real_COMSOL':te_rows,'self_convergence':summary['self_convergence'],
        'Python_peak_rss_bytes':float(resources[:,1].max()),'Python_min_system_free_bytes':float(resources[:,2].min()),
        'Python_elapsed_seconds':float(resources[-1,0]),'new_FEM_solves':2,'new_3D_solves':0,
        'production_authorized':False,'validated_scope':'Measured1D strip E/H and R/T only; neither radial3D nor internal-current error independently accepted'}
    write_json(out/'summary.json',combined)
    labels=[v['polarization']+' '+chr(65+i%4) for i,v in enumerate(final)]
    e=np.array([v['metrics']['E_relative_L2'] for v in final])*100
    h=np.array([v['metrics']['H_relative_L2'] for v in final])*100
    fig,axes=plt.subplots(1,3,figsize=(16,4.5),constrained_layout=True)
    x=np.arange(len(final))
    axes[0].bar(x-.18,e,.36,label='E');axes[0].bar(x+.18,h,.36,label='H')
    axes[0].axhline(1,color='k',ls=':',label='Prototype target1%')
    axes[0].set(xticks=x,xticklabels=labels,yscale='log',ylabel='Relative L2 error (%)',title='Final input-only VIE vs RCWA321')
    axes[0].tick_params(axis='x',rotation=50);axes[0].legend(fontsize=8)
    axes[1].bar(x,[100*max(v['metrics']['nonzero_E_relative_L2'],v['metrics']['nonzero_H_relative_L2']) for v in final])
    axes[1].axhline(1,color='k',ls=':')
    axes[1].set(xticks=x,xticklabels=labels,yscale='log',ylabel='Nonzero-order relative L2 error (%)',title='Scattering checked separately')
    axes[1].tick_params(axis='x',rotation=50)
    axes[2].bar(['Flat000','Strip010'],[100*v['source_field_max'] for v in te_rows],color=['#4080b0','#309060'])
    axes[2].axhline(.5,color='k',ls=':',label='Unchanged source gate0.5%')
    axes[2].set(yscale='log',ylabel='Full-spectrum incident error (%)',title='Actual COMSOL2D TE source audit');axes[2].legend(fontsize=8)
    fig.savefig(out/'validation.png',dpi=160);plt.close(fig)
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>自洽条带与二维TE验证</title>
<style>body{max-width:1350px;margin:35px auto;font:17px sans-serif;line-height:1.7}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:7px}</style>
<h1>自洽极化电流原型与二维TE源修复</h1><p>本轮只完成用户指定的前两项：Python条带原型、2个真实二维TE工况。没有3D任务、正式优化或350μm焦点/FWHM。</p>
<p>32个输入独立预测全部保存并冻结后才计算RCWA参考。最终241谐波/128轴向单元的8个工况，通过1%完整及非零频谱E/H目标、独立RCWA收敛和功率检查。A/B是原编码，C/D是预先固定的留出编码。内部电流自身的独立误差尚未量化；本轮验收的是外部复E/H与R/T。</p><img src="validation.png">
<table><tr><th>偏振</th><th>编码</th><th>完整E最大误差</th><th>完整H最大误差</th><th>非零E/H最坏</th><th>R/T绝对差/Pin最坏</th></tr>'''
    for v in final:
        m=v['metrics'];html+=f"<tr><td>{v['polarization']}</td><td>{v['pattern']}</td><td>{m['E_relative_L2']:.5%}</td><td>{m['H_relative_L2']:.5%}</td><td>{max(m['nonzero_E_relative_L2'],m['nonzero_H_relative_L2']):.5%}</td><td>{max(abs(e) for e in v['R_T_absolute_errors_over_Pin'].values()):.5%}</td></tr>"
    html+='''</table><p>原型以平界面为背景，用分层Green算子让未知极化响应自洽更新；不是将完整RCWA解的电流重新辐射。TE的Py、TM的Px/Pz、物理J系数、全部外部复E/H和线性残差均保留。功率侧流与无损吸收的解析来源明确记录。</p>
<p>二维TE显式全场周期端口入口先通过平界面Fresnel，再通过50nm条带RCWA对照。完整源0.5%门槛未放宽。历史默认散射源、旧库、3D失败与生产状态不自动升级。</p>
<p>详尽原始目录、哈希、收敛和资源见<a href="summary.json">summary.json</a>。这一原型是全局1D体积分求解器，尚不是经验证的三维分块快速模型。</p></html>'''
    (out/'report.html').write_text(html,encoding='utf8');print(out,flush=True)


if __name__=='__main__':main()
