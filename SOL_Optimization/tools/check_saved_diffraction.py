"""Cross-check Python diffraction against retained2D COMSOL solutions.

No solve is performed. A translationally invariant2D strip is embedded in a
two-row Cartesian grid (only q_y=0); this is not a3D radial SOL simulation.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import normalized,write_json
from solopt.comsol_backend.worker import new_run
from solopt.comsol_backend.model import start_server,interpolate
from solopt.comsol_backend.background import native_to_cylindrical
from solopt.propagation.periodic import PeriodicPropagator
from solopt.coupling.experiments import relative_error
from solopt.response_database.store import file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-job',required=True,help='A planar attempt folder containing task.json and solved_TE/TM.mph')
    args=parser.parse_args()
    source=Path(args.source_job).resolve()
    task=json.loads((source/'task.json').read_text(encoding='utf8'))
    if task['kind'] not in ('planar','planar_periodic'):
        parser.error('This independent check requires a retained2D periodic strip')
    cfg=normalized(task['config'])
    out=new_run(Path(__file__).resolve().parents[1]/'results','diffraction_check')
    write_json(out/'config_snapshot.json',cfg)
    width=max(len(task['pattern']),cfg['comsol']['supercell_cells'])*cfg['si']['cell_width_m']+2*cfg['comsol']['guard_nm']*1e-9
    n=int(np.ceil(width/10e-9));x=(np.arange(n)+.5)*width/n-width/2
    depth=cfg['si']['extraction_depth_m']
    maximum=cfg['comsol']['substrate_depth_nm']*1e-9
    depths=[depth+(maximum-depth)/3,depth+2*(maximum-depth)/3]
    index=complex(cfg['physics']['substrate_n'],-cfg['physics']['substrate_kappa'])
    client,server=start_server(cfg);results=[]
    try:
        for pol in ('TE','TM'):
            model_path=source/f'solved_{pol}.mph'
            model=client.load(model_path)
            def plane(d):
                values=interpolate(model,np.array([x,np.full(n,-d)]))
                # Native(x,y,z) -> physical Cartesian(x,z,-y) rotation is
                # implemented by the established (r,phi,z) helper.
                e=native_to_cylindrical(values[:3]);h=native_to_cylindrical(values[3:])
                return np.repeat(e[:,None,:],2,axis=1),np.repeat(h[:,None,:],2,axis=1)
            e,h=plane(depth)
            operator=PeriodicPropagator(e,h,width,cfg['si']['wavelength_m'],index)
            for target in depths:
                actual_e,actual_h=plane(target)
                predicted_e,predicted_h=operator.fields(target-depth)
                errors={'E':relative_error(predicted_e,actual_e),'H':relative_error(predicted_h,actual_h)}
                results.append({'polarization':pol,'source_depth_m':depth,'target_depth_m':target,
                                'complex_field_errors':errors,'passed':max(errors.values())<=cfg['locality']['numerical_tolerance'],
                                'source_model':str(model_path),'source_model_sha256':file_hash(model_path),
                                'diagnostics':operator.diagnostics})
                np.savez_compressed(out/f'planes_{pol}_{target*1e9:.0f}nm.npz',x_m=x,
                        source_E=e,source_H=h,comsol_E=actual_e,comsol_H=actual_h,
                        python_E=predicted_e,python_H=predicted_h,
                        metadata_json=json.dumps({'source':'COMSOL source/reference, Python propagated comparison',
                            'geometry':'2D translational strip; repeated y rows are an invariant embedding, not a3D FEM solve',
                            'source_model':str(model_path),'source_model_sha256':file_hash(model_path)}))
            client.remove(model)
    finally:
        client.disconnect();server.stop()
    summary={'passed':all(row['passed'] for row in results),'source':'Actual saved COMSOL2D models; no new solve',
             'scope':'Full vector outgoing diffraction in a2D invariant periodic strip, not radial3D reconstruction',
             'tolerance':cfg['locality']['numerical_tolerance'],'cases':results,'new_solves':0}
    write_json(out/'diffraction_validation.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4))
    for pol in ('TE','TM'):
        rows=[r for r in results if r['polarization']==pol]
        ax.plot([r['target_depth_m']*1e9 for r in rows],[max(r['complex_field_errors'].values())*100 for r in rows],'o-',label=pol)
    ax.axhline(100*cfg['locality']['numerical_tolerance'],color='red',linestyle='--',label='unchanged tolerance')
    ax.set(xlabel='Actual FEM comparison depth (nm)',ylabel='Complex E/H relative error (%)')
    ax.legend();fig.tight_layout();fig.savefig(out/'diffraction_errors.png',dpi=140);plt.close(fig)
    print(json.dumps({'run':str(out),'passed':summary['passed'],'cases':results},ensure_ascii=False),flush=True)
    return 0 if summary['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
