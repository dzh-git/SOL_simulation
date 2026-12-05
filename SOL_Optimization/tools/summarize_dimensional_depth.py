"""Regenerate a small scientific summary from retained diagnostic planes only."""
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
from solopt.comsol_backend.dimensional import compare_fields,comparable_pair
from solopt.coupling.rcwa1d import RCWA1D
from solopt.propagation.diagnostics import modal_plane


def load_case(path):
    path=Path(path)
    if (path/'extraction').is_dir():path=path/'extraction'
    report=json.loads((path/'diagnostics.json').read_text(encoding='utf8'))['cases'][0]
    with np.load(path/'case_0/planes_n64.npz',allow_pickle=False) as raw:
        arrays={k:np.array(raw[k]) for k in ('axis_m','depths_nm','fields')}
    return report,arrays,path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strip2d',required=True);parser.add_argument('--strip3d',required=True)
    parser.add_argument('--disk',action='append',required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    out=new_run(root/'results','dimensional_depth_summary')
    a,aa,pa=load_case(args.strip2d);b,bb,pb=load_case(args.strip3d)
    comparable_pair(a['source_task'],b['source_task'],a['mesh']['width_m'],b['mesh']['width_m'])
    pair=[]
    task=a['source_task'];rcwa={n:RCWA1D.from_task(task,'TM',n) for n in (41,81,161)}
    for d in aa['depths_nm']:
        ia=list(aa['depths_nm']).index(d);ib=list(bb['depths_nm']).index(d)
        reference={}
        for n,solver in rcwa.items():
            e,h=solver.fields(aa['axis_m'],-d*1e-9)
            reference[n]=np.repeat(np.concatenate([e,h])[:,None,:],len(aa['axis_m']),axis=1)
        row={'depth_nm':float(d),'3d_vs_2d':compare_fields(bb['fields'][ib],aa['fields'][ia]),
             '2d_vs_RCWA161':compare_fields(aa['fields'][ia],reference[161]),
             '3d_vs_RCWA161':compare_fields(bb['fields'][ib],reference[161]),
             'RCWA41_vs_161':compare_fields(reference[41],reference[161]),
             'RCWA81_vs_161':compare_fields(reference[81],reference[161])}
        pair.append(row)
        np.savez_compressed(out/f'strip_depth{int(d)}nm.npz',axis_m=aa['axis_m'],
            COMSOL_2D_embedded=aa['fields'][ia],COMSOL_3D=bb['fields'][ib],
            RCWA41=reference[41],RCWA81=reference[81],RCWA161=reference[161],
            metadata_json=json.dumps({'COMSOL_2D_source_sha256':a['source_model_sha256'],
                'COMSOL_3D_source_sha256':b['source_model_sha256'],
                'RCWA_source':'independent Python1D Fourier-modal solver; NOT COMSOL'}))
    disks=[load_case(p) for p in args.disk];disks.sort(key=lambda d:d[0]['source_task']['config']['comsol']['substrate_depth_nm'])
    changes=[]
    for (left,lf,lp),(right,rf,rp) in zip(disks,disks[1:]):
        comparable_pair(left['source_task'],right['source_task'],left['mesh']['width_m'],right['mesh']['width_m'])
        changes.append({'bottoms_nm':[left['source_task']['config']['comsol']['substrate_depth_nm'],right['source_task']['config']['comsol']['substrate_depth_nm']],
            'planes':[{'depth_nm':float(d),'comparison':compare_fields(rf['fields'][list(rf['depths_nm']).index(d)],lf['fields'][list(lf['depths_nm']).index(d)])}
                for d in sorted(set(lf['depths_nm'])&set(rf['depths_nm']))],
            'limitation':'Same absolute mesh-size rules; automatic tetrahedral remeshing changes local elements. Not strict same-local-mesh boundary isolation.'})
    summary={'source':'actual saved COMSOL complex E/H; independent RCWA explicitly labeled',
             'strip2d_directory':str(pa),'strip3d_directory':str(pb),'strip_comparison':pair,
             'strip2d':a,'strip3d':b,'disks':[d[0] for d in disks],'disk_directories':[str(d[2]) for d in disks],
             'boundary_distance_changes':changes,'production_authorized':False,
             'scope':'Translational strip is not radial curvature or square-clipped SOL. No focus/FWHM claimed.'}
    cfg=b['source_task']['config'];p=cfg['physics'];f=bb['fields'][0];width=b['mesh']['width_m']
    modes=modal_plane(f[:3],f[3:],width,cfg['si']['wavelength_m'],complex(p['substrate_n'],-p['substrate_kappa']))
    order_powers=[]
    for order in [(-1,0),(0,0),(1,0)]:
        iy,ix=modes.index(order);e=modes.down_E[:,iy,ix];h=modes.down_H[:,iy,ix]
        order_powers.append({'order':list(order),'downward_power_W':float(-.5*np.real(e[0]*h[1].conj()-e[1]*h[0].conj())*width**2)})
    summary['strip3d_nonzero_order_power_at100nm']=order_powers
    write_json(out/'summary.json',summary)
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for data,label in [(aa,'COMSOL2D'),(bb,'COMSOL3D')]:
        line=data['fields'][0,0].mean(axis=0)
        axes[0].plot(data['axis_m']*1e9,line.real,label=label+' Re Ex')
        axes[0].plot(data['axis_m']*1e9,line.imag,'--',label=label+' Im Ex')
    axes[0].set(xlabel='x (nm)',ylabel='Ex (V/m)',title='Same strip, depth100nm');axes[0].legend(fontsize=8)
    for report,fields,path in disks:
        g=report['grids'][-1];bottom=report['source_task']['config']['comsol']['substrate_depth_nm']
        depth=[c['source_depth_nm'] for c in g['comparisons']]
        for component,style in [('E','-o'),('H','--s')]:
            axes[1].plot(depth,[100*c['outgoing_total'][component+'_relative_L2'] for c in g['comparisons']],style,label=f'{bottom:g}nm {component}')
        axes[2].plot([p['depth_nm'] for p in g['planes']],
                     [100*p['evanescent_E_spectral_fraction'] for p in g['planes']],'-o',label=f'Bottom {bottom:g}nm')
    axes[1].axhline(.5,color='k',linestyle=':',label='0.5% threshold')
    axes[1].set(xlabel='Source depth (nm)',ylabel='Complex-vector relative L2 error (%)',title='75nm propagation; full spectrum');axes[1].legend(fontsize=8)
    axes[2].set(xlabel='Depth (nm)',ylabel='Evanescent spectral E norm squared (%)',title='Physical tails decay; numerical floor remains',yscale='log');axes[2].legend(fontsize=8)
    fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    rows=[]
    for d in disks:
        r=d[0];bottom=r['source_task']['config']['comsol']['substrate_depth_nm'];c=r['grids'][-1]['comparisons'][0]['outgoing_total']
        rows.append(f'<tr><td>{bottom:g}nm</td><td>{c["E_relative_L2"]:.3%}</td><td>{c["H_relative_L2"]:.3%}</td></tr>')
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>二维与深度诊断</title>
<style>body{font:17px sans-serif;max-width:1200px;margin:40px auto;line-height:1.7}table{border-collapse:collapse}td,th{padding:8px 18px;border:1px solid #ccc}img{width:100%}</style>
<h1>二维等价与衬底深度诊断</h1><p>本轮只做小模型。条带三维扫掠与二维TM/RCWA的场对照通过，但128网格源审计在两个空气面失败，完整条带基准仍未验收。二维是平移不变条带，不是m=0轴对称。圆盘加深仍未达到完整0.5%门槛，未运行正式优化。</p>
<img src="comparison.png"><h2>圆盘固定100→175nm面组</h2><table><tr><th>底部深度</th><th>E相对L2</th><th>H相对L2</th></tr>'''+''.join(rows)+'''</table>
<p>更深面组与完整复E/H、入射审计、功率、RCWA对照见<a href="summary.json">summary.json</a>。传播级单独过滤结果仅为诊断，未替代完整复场门槛。加深时保持绝对网格尺寸规则，但自由四面体重新划分，底部距离差异并非严格同局部网格实验。</p>
<p>两个模型的结果按原始幅相逐点比较，无拟合归一化。条带64网格源审计最坏0.469%，128网格z225/275/350nm分别0.543/0.301/0.910%，因此未证明源全频谱采样收敛。128网格传播E/H仍为0.0869/0.1216%。曲率、方形裁切和正式160μm结构尚未验收。</p></html>'''
    (out/'report.html').write_text(text,encoding='utf8')
    print(out,flush=True)


if __name__=='__main__':main()
