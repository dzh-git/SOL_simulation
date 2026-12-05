"""Render small-model diagnostics from preserved actual fields (no COMSOL)."""
from pathlib import Path,PureWindowsPath
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import write_json
from solopt.comsol_backend.worker import new_run
from solopt.propagation.diagnostics import modal_plane
from solopt.response_database.store import file_hash


def source_model_in_project(root,case):
    """Prefer the local preserved copy, never a surviving original absolute path."""
    root=Path(root).resolve()
    if case.get('source_project_relative_model'):
        local=root/case['source_project_relative_model']
    else:
        historical=case['source_model']
        parts=(PureWindowsPath(historical) if '\\' in historical else Path(historical)).parts
        indices=[i for i,p in enumerate(parts) if p=='results']
        if not indices:raise ValueError('Source has no project-relative results provenance')
        local=root.joinpath(*parts[indices[-1]:])
    local=local.resolve()
    if not local.is_relative_to(root) or not local.is_file():raise ValueError('Paired local source model missing')
    if file_hash(local)!=case['source_model_sha256']:raise ValueError('Local source model checksum differs')
    return local


def saved_modes(fields,period,cfg):
    p=cfg['physics']
    return [modal_plane(f[:3],f[3:],period,p['wavelength_nm']*1e-9,
                       complex(p['substrate_n'],-p['substrate_kappa'])) for f in fields]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--planes-run',required=True)
    parser.add_argument('--fixed-run',required=True);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];source=Path(args.planes_run).resolve()
    data=json.loads((source/'diagnostics.json').read_text(encoding='utf8'))
    fixed=json.loads((Path(args.fixed_run)/'fixed_neighborhood_summary.json').read_text(encoding='utf8'))
    out=new_run(root/'results','diagnostic_summary');rows=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for case,ax in zip(data['cases'],axes.flat):
        finest=case['grids'][-1];case_dir=source/f'case_{case["case"]}_{case["pattern"]}'
        actual_max=max(max(c['errors']['outgoing'][f]['relative_L2'] for f in ('E','H')) for c in finest['comparisons'])
        prop_max=max(max(c['errors']['bidirectional_propagating'][f]['relative_L2'] for f in ('E','H')) for c in finest['comparisons'])
        row={'case':case['case'],'period_um':case['period_m']*1e6,'pattern':case['pattern'],
            'dense_step_nm':finest['actual_step_nm'],'outgoing_max_E_H_relative_L2':actual_max,
            'bidirectional_propagating_only_max_E_H_relative_L2':prop_max,
            'source_upward_to_downward_power':finest['planes'][0]['power']['upward_to_downward_power'],
            'source_nonzero_order_E_norm':finest['planes'][0]['nonzero_order_E_relative_L2'],
            'max_exact_face_E_fixed_error':max(r['E_t']['fixed_scale_max'] for r in case['opposite_faces']),
            'max_exact_face_H_fixed_error':max(r['H_t']['fixed_scale_max'] for r in case['opposite_faces']),
            'source_analytic_E_relative_L2':finest['planes'][0].get('analytic_E',{}).get('relative_L2'),
            'source_analytic_H_relative_L2':finest['planes'][0].get('analytic_H',{}).get('relative_L2')}
        original=source_model_in_project(root,case).parent/'power_TM.json'
        row['original_power_audit']=json.loads(original.read_text())
        rows.append(row)
        for key,linestyle in [('outgoing','-'),('bidirectional_propagating','--')]:
            for field,color in [('E','tab:blue'),('H','tab:orange')]:
                values=[max(c['errors'][key][field]['relative_L2'] for c in g['comparisons'])*100 for g in case['grids']]
                ax.plot([g['actual_step_nm'] for g in case['grids']],values,linestyle+'o',color=color,label=f'{key} {field}')
        ax.axhline(.5,color='red',linestyle=':',label='0.5% threshold')
        ax.set(title=f'{case["period_m"]*1e6:.1f} um cell, code {case["pattern"]}',
            xlabel='Actual transverse export step (nm)',ylabel='Worst complex-field relative L2 (%)',yscale='log')
        ax.legend(fontsize=7)
        # Additional all-six modal coefficients computed only from retained raw fields.
        task=json.loads((case_dir/'source_task.json').read_text());cfg=task['config']
        for g in case['grids']:
            with np.load(case_dir/f'planes_n{g["n"]}.npz') as saved:fields=saved['fields'];depths=saved['depths_m']
            modes=saved_modes(fields,case['period_m'],cfg)
            np.savez_compressed(out/f'case{case["case"]}_modes_n{g["n"]}.npz',depths_m=depths,
                qx=modes[0].qx,qy=modes[0].qy,beta=modes[0].beta,
                **{name:np.array([getattr(m,name) for m in modes]) for name in ('down_E','down_H','up_E','up_H','total_E','total_H')},
                metadata_json=json.dumps({'source':'Python modal decomposition of original COMSOL raw planes',
                    'raw_planes':str(case_dir/f'planes_n{g["n"]}.npz'),'source_model_sha256':case['source_model_sha256'],
                    'time':'exp(+i omega t)','spectral_origin':'physical x=y=0'}))
    fig.suptitle('Same saved COMSOL solutions; sampling only changes (no new solve)')
    fig.tight_layout();fig.savefig(out/'sampling_and_planes.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for case in data['cases']:
        g=case['grids'][-1];depth=[r['depth_m']*1e9 for r in g['planes']]
        label=f'{case["period_m"]*1e6:.1f}um {case["pattern"]}'
        axes[0].plot(depth,[r['power']['upward_to_downward_power']*100 for r in g['planes']],'o-',label=label)
        axes[1].plot(depth,[r['nonzero_order_E_relative_L2']*100 for r in g['planes']],'o-',label=label)
    axes[0].set(xlabel='GaN depth (nm)',ylabel='Upward/downward propagating power (%)',yscale='log')
    axes[1].set(xlabel='GaN depth (nm)',ylabel='Nonzero-order E spectral norm (%)',yscale='log')
    for ax in axes:ax.legend()
    fig.tight_layout();fig.savefig(out/'reflection_and_orders.png',dpi=150);plt.close(fig)
    summary={'source':'Preserved COMSOL fields and Python diagnostic postprocessing','cases':rows,
        'planes_run':str(source),'fixed_run':str(Path(args.fixed_run).resolve()),
        'fixed_pair_comparisons':fixed['comparisons'],'new_COMSOL_solves_in_this_summary':0,
        'cautions':['Propagating-only bidirectional result is a diagnostic filtered comparison, not the 0.5% acceptance test.',
            'Unfiltered upward evanescent continuation amplifies numerical noise; never use it as a production repair.',
            'Uniform control nonzero transverse orders are numerical artifacts; patterned code010 nonzero orders can be physical.',
            'Fixed-pair FEM errors are not independently bounded solely by planar010/101 checks.']}
    write_json(out/'summary.json',summary)
    html='<html><meta charset="utf-8"><title>Small diagnostic evidence</title><body><h1>Small diagnostic evidence</h1><p>Actual saved COMSOL fields; Python analysis. No production acceptance.</p><img width="1000" src="sampling_and_planes.png"><img width="1000" src="reflection_and_orders.png"><pre>'+json.dumps(summary,ensure_ascii=False,indent=2)+'</pre></body></html>'
    (out/'report.html').write_text(html,encoding='utf8');print(out)


if __name__=='__main__':main()
