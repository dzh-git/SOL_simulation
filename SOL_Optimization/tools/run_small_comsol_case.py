"""One small COMSOL case via the supported guarded mph backend; never optimizes."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.configuration import load_config,write_json
from solopt.geometry.coding import cell_count
from solopt.comsol_backend.worker import new_run,run_task
from solopt.coupling.experiments import _load_fields,_uniform_height_check,propagation_plane_check,audit_acceptance


def validate_case(cfg,kind,pattern):
    if not pattern or set(pattern)-{'0','1'}:
        raise ValueError('An explicit binary pattern is required')
    if kind=='periodic3d':
        if cfg['geometry']['period_um']>cfg['locality']['validation_period_um']:
            raise ValueError('This helper accepts only validation-size3D profiles, not the production160um cell')
        if len(pattern)!=cell_count(cfg['si']['period_m'],cfg['si']['cell_width_m']):
            raise ValueError('Pattern length must cover square corners')
    elif len(pattern)>cfg['comsol']['supercell_cells']:
        raise ValueError('Small planar helper must stay inside the fixed supercell')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'configs/local_validation.json'))
    parser.add_argument('--pattern',required=True)
    parser.add_argument('--kind',choices=['periodic3d','planar'],default='periodic3d')
    args=parser.parse_args(argv)
    cfg=load_config(args.config);validate_case(cfg,args.kind,args.pattern)
    root=Path(__file__).resolve().parents[1]
    out=new_run(root/'results','single_small_case')
    write_json(out/'config_snapshot.json',cfg)
    print('Run:',out,flush=True)
    record=run_task(cfg,out/'job',args.kind,args.pattern)
    result={'source':'COMSOL','pattern':args.pattern,'kind':args.kind,
            'power_checks':{pol:audit_acceptance(audit,cfg['locality']['numerical_tolerance'])
                            for pol,audit in record['power_audits'].items()},'record':record,
            'production_authorized':False}
    if args.kind=='periodic3d':
        fields=_load_fields(record['artifact_directory'],'TM',3)
        if len(set(args.pattern))==1:
            height=cfg['si']['height_m'] if set(args.pattern)=={'1'} else 0.
            result['analytic_check']=_uniform_height_check(fields,cfg,height)
        result['propagation_check']=propagation_plane_check(fields,cfg['si']['period_m'],
                    cfg['si']['wavelength_m'],complex(cfg['physics']['substrate_n'],-cfg['physics']['substrate_kappa']),
                    cfg['locality']['numerical_tolerance'])
    checks=list(result['power_checks'].values())+[result[key] for key in ('analytic_check','propagation_check') if key in result]
    result['measured_checks_passed']=all(row['passed'] for row in checks)
    write_json(out/'simulation_summary.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0 if result['measured_checks_passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
