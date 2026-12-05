"""Render auditable small3D repair results; no solver or source mutation."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.comsol_backend.worker import new_run
from solopt.configuration import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',action='append',required=True)
    p.add_argument('--patterned-case');args=p.parse_args()
    root=Path(__file__).resolve().parents[1];out=new_run(root/'results','nonzero3d_repair_summary')
    rows=[]
    for folder in args.case+([args.patterned_case] if args.patterned_case else []):
        folder=Path(folder).resolve();row=json.loads((folder/'simulation_summary.json').read_text(encoding='utf8'))
        cfg=json.loads((folder/'job/task.json').read_text(encoding='utf8'))['config']
        row['summary_relative_path']=(folder/'simulation_summary.json').relative_to(root).as_posix()
        row['period_um']=cfg['geometry']['period_um'];row['cell_width_nm']=cfg['geometry']['cell_width_nm']
        rows.append(row)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    uniform=[r for r in rows if 'analytic_check' in r]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for r in uniform:
        label=f'{r["period_um"]:g}um covered cell'
        axes[0].plot(['E','H'],[r['analytic_check']['errors']['complex_E']*100,r['analytic_check']['errors']['complex_H']*100],'o-',label=label)
        plane=r['propagation_check']
        axes[1].plot(['E','H'],[plane['complex_E_relative']*100,plane['complex_H_relative']*100],'o-',label=label)
    axes[0].set(title='Full complex fields vs raised-interface analytic solution',ylabel='Relative error (%)',yscale='log')
    axes[1].set(title='Python vs independent COMSOL second plane',ylabel='Relative error (%)',yscale='log')
    for ax in axes:ax.axhline(.5,color='red',linestyle='--',label='unchanged0.5%');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'repaired_uniform_errors.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(len(rows),2,figsize=(9,3.5*len(rows)),squeeze=False)
    for r,(ax,ay) in zip(rows,axes):
        # Prefer the local original attempt even after relocation.
        folder=root/Path(r['summary_relative_path']).parent/'job'
        attempt=folder/Path(r['record']['artifact_relative_directory'])
        with np.load(attempt/'fields_TM.npz') as data:e=data['E'];x=data['x_m']
        spacing=x[1]-x[0]
        extent=[(x[0]-spacing/2)*1e9,(x[-1]+spacing/2)*1e9,
                (x[0]-spacing/2)*1e9,(x[-1]+spacing/2)*1e9]
        image=ax.imshow(abs(e[0]),extent=extent,origin='lower',vmin=0,vmax=float(np.max(abs(e[0]))));fig.colorbar(image,ax=ax,label='|Ex| (V/m)')
        image=ay.imshow(np.angle(e[0]),extent=extent,origin='lower',vmin=-np.pi,vmax=np.pi,cmap='twilight');fig.colorbar(image,ax=ay,label='arg(Ex) (rad)')
        state='passed' if r['measured_checks_passed'] else 'FAILED'
        ax.set(title=f'Actual COMSOL {r["period_um"]}um, {r["pattern"]}: {state}',xlabel='x (nm)',ylabel='y (nm)')
        ay.set(xlabel='x (nm)',ylabel='y (nm)')
    fig.tight_layout();fig.savefig(out/'actual_source_fields.png',dpi=150);plt.close(fig)
    summary={'scope':'Small uniform raised-interface baseline repair; patterned checks separately reported',
        'source':'Actual original COMSOL E/H and labelled analytic/Python comparisons','production_authorized':False,
        'uniform_all_checks_passed':all(r['measured_checks_passed'] for r in uniform),'cases':rows}
    write_json(out/'summary.json',summary)
    text='<html lang="zh-CN"><meta charset="utf-8"><title>非零三维基准修复</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:auto}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>非零三维均匀浮雕基准修复</h1><p>全场周期端口、正确输入功率和全局相位；实际入射场独立检查。局部近似和非均匀精度不随均匀基准自动通过。</p><img src="repaired_uniform_errors.png"><img src="actual_source_fields.png"><pre>'+json.dumps(summary,ensure_ascii=False,indent=2)+'</pre></html>'
    (out/'report.html').write_text(text,encoding='utf8');print(out)


if __name__=='__main__':main()
