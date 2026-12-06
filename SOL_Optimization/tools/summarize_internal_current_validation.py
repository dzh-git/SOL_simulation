"""Render scoped internal-current results and actual fixed-mesh preflight."""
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
    parser.add_argument('--currents',required=True);parser.add_argument('--te',required=True)
    parser.add_argument('--mesh',required=True);a=parser.parse_args()
    cp=Path(a.currents).resolve();tp=Path(a.te).resolve();mp=Path(a.mesh).resolve()
    cs=cp/'summary.json';ts=tp/'summary.json';ms=mp/'preflight_result.json'
    currents=json.loads(cs.read_text(encoding='utf8'));te=json.loads(ts.read_text(encoding='utf8'));mesh=json.loads(ms.read_text(encoding='utf8'))
    if currents.get('diagnostic_schema_version')!=2:raise ValueError('Use explicit bandlimited/unfiltered verdict schema2')
    out=new_run(Path(__file__).resolve().parents[1]/'results','internal_current_summary')
    combined={'sources':{'current':{'path':str(cs),'sha256':file_hash(cs)},'TE':{'path':str(ts),'sha256':file_hash(ts)},
                        'mesh':{'path':str(ms),'sha256':file_hash(ms)}},
        'bandlimited_current_working_target_passed':currents['bandlimited_current_working_target_passed'],
        'unfiltered_current_target_passed':currents['unfiltered_current_target_passed'],
        'unfiltered_reference_working_budget_passed':currents['unfiltered_reference_working_budget_passed'],
        'full_internal_current_accepted':False,'current':currents,'TE':te,'mesh_preflight':mesh,
        'new_FEM_solves':0,'new_3D_solves':0,'production_authorized':False,
        'decision':'No 3D solve this round: actual mesh preflight passes, but unfiltered TM material-current reference is not within working convergence budget.',
        'scope':'241 Fourier orders and128axial-cell averages pass measured comparisons; no corner/pointwise/full3D validation'}
    write_json(out/'summary.json',combined)
    fig,axes=plt.subplots(1,3,figsize=(16,4.7),constrained_layout=True)
    labels=[];values=[];reference=[]
    for pair in currents['AB_current_differences']:
        for region in ('central9','target'):
            labels.append(pair['polarization']+' '+('central9' if region=='central9' else 'target'))
            values.append(100*pair['comparisons'][-1]['regions'][region]['relative_L2'])
            reference.append(100*pair['difference_reference_convergence'][-1]['regions'][region]['relative_L2'])
    x=np.arange(len(values));axes[0].bar(x-.18,values,.36,label='VIE vs RCWA501')
    axes[0].bar(x+.18,reference,.36,label='RCWA401 to501 change')
    axes[0].axhline(1,color='k',ls=':',label='Working target1%')
    axes[0].set(xticks=x,xticklabels=labels,yscale='log',ylabel='Complex current difference error (%)',title='A/B induced currents,241-order band')
    axes[0].tick_params(axis='x',rotation=40);axes[0].legend(fontsize=8)
    final=currents['final_cases'];labels=[];band=[];full=[]
    for row in final:
        key=row['polarization']+'_'+row['pattern'];name='C' if row['pattern']=='10101010101010101' else ('A' if row['pattern']=='01000111110000010' else 'B')
        labels.append(row['polarization']+' '+name);band.append(100*row['comparisons']['full_relief']['relative_L2'])
        full.append(100*currents['unfiltered_material_comparisons'][key][-1]['regions']['full_relief']['relative_L2'])
    x=np.arange(len(labels));axes[1].bar(x-.18,band,.36,label='Same241-order output band')
    axes[1].bar(x+.18,full,.36,label='Unfiltered material norm')
    axes[1].axhline(1,color='k',ls=':');axes[1].set(xticks=x,xticklabels=labels,ylabel='Full relief current error (%)',title='Full TM current remains unaccepted')
    axes[1].tick_params(axis='x',rotation=40);axes[1].legend(fontsize=8)
    row=te['comparisons'][-1]
    labels=['FEM J','VIE J','FEM H','VIE implied H']
    v=[row[k]['relative_L2']*100 for k in ('FEM_vs_RCWA','VIE_vs_RCWA','FEM_vs_RCWA_H','VIE_implied_vs_RCWA_H')]
    axes[2].bar(labels,v,color=['#377eb8','#4daf4a','#377eb8','#4daf4a'])
    axes[2].set(yscale='log',ylabel='Relative L2 vs RCWA501 (%)',title='Saved50nm TE strip: no new FEM solve')
    axes[2].tick_params(axis='x',rotation=40)
    fig.savefig(out/'validation.png',dpi=165);plt.close(fig)
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>内部电流核验</title>
<style>body{max-width:1350px;margin:35px auto;font:17px sans-serif;line-height:1.7}img{width:100%}td,th{border:1px solid #aaa;padding:7px}table{border-collapse:collapse}</style>
<h1>内部电流：同带结果与完整材料范数分开报告</h1>
<p>本轮0新增FEM求解。先复用冻结VIE电流并计算独立RCWA，再只读提取原TE解。实际三维固定网格预检通过；本轮未装配/求解三维，0.5%场门槛未判定。160μm/350μm及FWHM仍未验证。</p>
<p>241阶横向频带、128轴向单元平均下，A/B中央与目标位电流差达到暂用1%工作目标。用户本轮要求报告误差，并未指定新的内部正式阈值。完整TM材料电流和其参考尚未验收：TM样本C不截输出电流频谱时差异约1.0005%，RCWA401→501本身仍变化0.3718%。不能把同带通过扩大为全部高频通过。</p><img src="validation.png">
<table><tr><th>偏振</th><th>区域</th><th>同带ΔJ相对误差</th><th>同带RCWA401→501变化</th><th>未截带ΔJ差异</th><th>未截带参考变化</th></tr>'''
    for pair in currents['AB_current_differences']:
        for region in ('central9','target'):
            v=pair['comparisons'][-1]['regions'][region]['relative_L2'];c=pair['difference_reference_convergence'][-1]['regions'][region]['relative_L2']
            u=pair['unfiltered_material_current_differences'][-1]['regions'][region]['relative_L2'];uc=pair['unfiltered_difference_reference_convergence'][-1]['regions'][region]['relative_L2']
            html+=f"<tr><td>{pair['polarization']}</td><td>{region}</td><td>{v:.5%}</td><td>{c:.5%}</td><td>{u:.5%}</td><td>{uc:.5%}</td></tr>"
    html+='''</table><p>ΔJ定义为B−A，保留复相位；先形成材料/分区电流再投影。轴向为解析单元平均，范数使用dz权重；固定尺度J0=ωε0|εring−εair||E0|，另报相对ΔJ误差。未截带材料范数由精确Gram积分获得，仍是轴向平均而非边角点值。</p>
<p>TE保存MPH未变，FEM、RCWA和VIE同几何投影电流一致；内部E/H也已比较。VIE implied E/H是分片Py通过Green算子产生的解析单元平均，区别于保存的collocation E和电流未知量。</p>
<p>网格预检使用实际公共COMSOL种子：两深度的上部33396个二阶节点与连接完全相同、周期面配对通过；有效物理厚度/输出端口改变，500nm模型下面的额外域inactive。没有study/solver，不据此签发场精度通过。</p>
<p>完整数值、哈希、三组来源和明确False状态见<a href="summary.json">summary.json</a>。后续先改善完整TM参考/边角表示，再决定三维场对照。</p></html>'''
    (out/'report.html').write_text(html,encoding='utf8');print(out,flush=True)


if __name__=='__main__':main()
