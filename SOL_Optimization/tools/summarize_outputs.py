"""Regenerate the latest output-observable report from saved results only."""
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
    for name in ('strip','disk','grid','radial','baseline'):parser.add_argument('--'+name,required=True)
    a=parser.parse_args();root=Path(__file__).resolve().parents[1]
    paths={k:Path(getattr(a,k)).resolve()for k in ('strip','disk','grid','radial','baseline')}
    data={k:json.loads((v/('preflight.json' if k=='baseline' else 'summary.json')).read_text(encoding='utf8'))for k,v in paths.items()}
    out=new_run(root/'results','output_goal_summary');strip,disk,grid,radial=(data[k]for k in ('strip','disk','grid','radial'))
    row=grid['predictions'][-1]
    summary={'sources':{k:{'directory':str(v),'sha256':file_hash(v/('preflight.json' if k=='baseline' else 'summary.json'))}for k,v in paths.items()},
        'new_FEM_solves_by_this_postprocessor':0,'new_VIE_solves_by_this_postprocessor':0,'campaign_new_FEM_solves':2,
        'strip_max_image_relative_L2':max(r['grids'][-1]['power_density_relative_L2']for r in strip['cases']),
        'strip_max_reference_image_change':max(r['RCWA321_to401_outputs']['power_density_relative_L2']for r in strip['cases']),
        'disk_two_mesh_image_change':disk['mesh_comparison']['design_plane']['power_density_relative_L2'],
        'small_grid_VIE_vs_FEM_image_relative_L2':row['design_plane']['power_density_relative_L2'],
        'small_grid_VIE_vs_FEM_nonzero_modes_relative_L2_same_global_phase':row['nonzero_outgoing_modes']['shared_phase_aligned_relative_L2'],
        'radial_AB_numerical_representation_changes':{k:v['power_density_relative_L2']for k,v in radial['representation_changes'].items()},
        'radial_AB_measured_rankings_stable':all(v['same_measured_order']for v in radial['rankings'].values()),
        'full160um_output_model_validated':False,'full160um_design_plane_available':False,
        'production_authorized':False,'scope':'Bounded output-observable validation; full160um reduced-model work remains unfinished'}
    write_json(out/'summary.json',summary)
    fig,axes=plt.subplots(2,2,figsize=(10,9),constrained_layout=True)
    for i,label in enumerate(('A64','A96','B64','B96')):
        # Prefer THIS project copy, even while the original absolute path exists.
        source=root/'results'/Path(radial['cases'][label]['directory']).name
        with np.load(source/'prediction.npz',allow_pickle=False)as f:
            e,h=f['E'],f['H'];flux=-.5*np.real(e[0]*h[1].conj()-e[1]*h[0].conj())
        artist=axes.flat[i].imshow(flux,origin='lower',extent=[-.6,.6,-.6,.6])
        axes.flat[i].set(title=label+' (2.3um square radial cell)',xlabel='x(um)',ylabel='y(um)');fig.colorbar(artist,ax=axes.flat[i],label='DownwardW/m2')
    fig.suptitle('Input-only3D globalVIE:350um design plane, NOT160umSOL')
    fig.savefig(out/'radial_design_planes.png',dpi=145);plt.close(fig)
    html='<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{max-width:1200px;margin:30px auto;font:18px/1.6 sans-serif}img{width:100%}</style><h1>输出观测量与三维小模型</h1><p>本报告仅从保存结果重绘，0新增FEM/VIE。条带图误差最大0.0570%，200nm圆盘网格图变化0.2645%，三维Python对FEM图误差0.2674%。2.3μm径向A/B自收敛图变化4.05%/3.25%，测量排序稳定，未认证严格误差界。</p><p><b>160μm确定编码已准备，但可信快速三维模型和正式设计面尚未完成。</b></p><img src="radial_design_planes.png"><p><a href="summary.json">全部来源哈希和适用范围</a></p><p><a href="../../docs/OUTPUT_OBSERVABLES.md">完整中文报告和下一步</a></p></html>'
    (out/'report.html').write_text(html,encoding='utf8');print(out,flush=True)


if __name__=='__main__':main()
