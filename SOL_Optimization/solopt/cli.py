"""Portable one-command workflow with explicit resume and production gates."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from .configuration import load_config, normalized, response_signature, target_signature, geometry_signature, validation_signature, signature, write_json
from .comsol_backend.worker import environment, new_run
from .coupling.experiments import workflow_snapshot, run_validation, build_responses, enumerate_codes
from .response_database.store import ResponseStore, require_gate
from .reporting.report import write_report
from .errors import MissingResponses


PROJECT = Path(__file__).resolve().parents[1]


def database_namespace(cfg):
    directory=Path(cfg['database']['directory'])
    if not directory.is_absolute():
        directory=PROJECT/directory
    return directory/response_signature(cfg)


def gate_filename(cfg):
    return 'validation_gate_'+validation_signature(cfg)+'.json'


def _gate(path, cfg, production=False, store=None):
    if not Path(path).is_file():
        raise ValueError('Validation gate missing; run validate first')
    gate = json.loads(Path(path).read_text(encoding='utf8'))
    if gate.get('response_signature') != response_signature(cfg) or gate.get('geometry_signature') != geometry_signature(cfg):
        raise ValueError('Validation gate configuration/geometry signature mismatch')
    if gate.get('validation_signature') != validation_signature(cfg):
        raise ValueError('Validation contract signature mismatch')
    if production:
        require_gate(path, response_signature(cfg), geometry_signature(cfg), validation_signature(cfg), store)
        if not cfg['locality']['full_sweep'] or not gate.get('tested_scope',{}).get('full_sweep'):
            raise ValueError('Finite local validation cannot authorize production optimization')
    elif not all(gate.get('checks',{}).get(key,False) for key in ('background','numerical')):
        raise ValueError('Background/numerical gate failed; response collection stopped')
    return gate


def _seeds(cfg):
    from .initialization.fresnel import fresnel_pattern
    initial = [cfg['geometry']['binary_pattern']] if cfg['geometry']['binary_pattern'] is not None else []
    initial.extend(fresnel_pattern(cfg['si']['period_m'],cfg['si']['cell_width_m'],
        cfg['si']['wavelength_m'],complex(cfg['physics']['substrate_n'],-cfg['physics']['substrate_kappa']),
        cfg['si']['focal_depth_m'],phase,threshold)
        for phase in cfg['optimization']['phase_offsets'] for threshold in cfg['optimization']['thresholds'])
    return list(dict.fromkeys(initial))


def run_optimization(cfg, store, out, gate_path, resume=False):
    from .nearfield.forward import LocalForwardModel
    from .optimization.search import optimize
    _gate(gate_path,cfg,production=True,store=store)
    codes = enumerate_codes(cfg)
    missing = store.missing(codes)
    out = Path(out)
    if missing:
        result={'status':'missing_responses','missing_codes':list(missing),
                'note':'离线补算这些真实COMSOL响应后显式resume；候选评估不启动COMSOL。'}
        write_json(out/'missing_responses.json',result)
        return result
    model=LocalForwardModel(cfg,store,out/'contributions',gate_path=gate_path)
    version=store.version
    initial=_seeds(cfg)
    options=cfg['optimization']
    checkpoint=out/'optimization_checkpoint.json'
    result=optimize(initial,model.evaluate,algorithm=options['algorithm'],iterations=options['iterations'],
                    seed=options['seed'],population=options['population'],checkpoint_path=checkpoint,
                    resume=resume and checkpoint.exists(),
                    cache_signature=signature({'target':target_signature(cfg),'database_version':version}))
    if store.version != version:
        raise ValueError('Database version changed during optimization')
    write_json(out/'optimization.json',result)
    if result.get('pending'):
        write_json(out/'missing_responses.json',{'status':'missing_responses','candidates':result['pending']})
    if result.get('best'):
        pattern=result['best']['pattern']
        metrics=model.finalize(pattern)
        write_json(out/'selected_metrics.json',metrics)
        np.savez_compressed(out/'target_fields.npz',E=model.current_E,H=model.current_H,
                            x_m=model.target_axis,y_m=model.target_axis,pattern=np.asarray(pattern),
                            metadata_json=json.dumps({'source':'Python local reconstruction and periodic propagation',
                                                      'response_origin':'COMSOL','response_version':version,
                                                      'valid_focus':None,'fwhm_m':None}))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description='SOL真实近场验证、离线响应库与受门槛控制的Python优化')
    parser.add_argument('command',choices=['check','validate','database','optimize','all','full','report','propagate','configure'])
    parser.add_argument('--config',default=None)
    parser.add_argument('--run-dir',help='Existing run directory: explicit resume/postprocessing; config must match')
    parser.add_argument('--algorithm',choices=['dbs','sa','ga','bpso','nsga2'])
    parser.add_argument('--nearfield',help='Saved complete3D fields_TM.npz with adjacent original task.json/MPH')
    parser.add_argument('--fine-source',action='store_true',help='Use actual2x finer saved source export')
    parser.add_argument('--output',help='New JSON configuration path for configure')
    parameter_paths={'focal_depth_um':('target','focal_depth_um'),
                     'wavelength_nm':('physics','wavelength_nm'),
                     'substrate_n':('physics','substrate_n'),'substrate_kappa':('physics','substrate_kappa'),
                     'ring_n':('physics','ring_n'),'ring_kappa':('physics','ring_kappa'),
                     'cell_width_nm':('geometry','cell_width_nm'),
                     'ring_height_nm':('geometry','ring_height_nm'),'period_um':('geometry','period_um')}
    for name in parameter_paths:
        parser.add_argument('--'+name.replace('_','-'),type=float)
    parser.add_argument('--clear-pattern',action='store_true',help='Explicitly discard an old binary pattern after geometry edits')
    args=parser.parse_args(argv)
    if args.command=='propagate' and not args.nearfield:
        parser.error('propagate requires --nearfield')
    if args.command!='configure' and (args.output or args.clear_pattern or any(getattr(args,k) is not None for k in parameter_paths)):
        parser.error('Design edit options require configure; use --config to run a case')
    saved=Path(args.run_dir)/'config_snapshot.json' if args.run_dir else None
    config_path=args.config or (str(saved) if saved and saved.is_file() else str(PROJECT/'configs/local_validation.json'))
    if args.command=='propagate' and not args.config and not args.run_dir:
        from .postprocessing import source_configuration
        cfg=source_configuration(args.nearfield)
    else:
        cfg=load_config(config_path)
    if args.command=='configure':
        if not args.output:
            parser.error('configure requires --output for a new configuration')
        destination=Path(args.output)
        if destination.exists():
            raise FileExistsError('Configuration output exists; choose a new path or edit it explicitly')
        old_response,old_target=response_signature(cfg),target_signature(cfg)
        for name,(section,key) in parameter_paths.items():
            if getattr(args,name) is not None:
                cfg[section][key]=getattr(args,name)
        if args.clear_pattern:
            cfg['geometry']['binary_pattern']=None
        cfg=normalized(cfg)
        cfg.pop('si',None)
        write_json(destination,cfg)
        print(json.dumps({'configuration':str(destination.resolve()),
                         'response_reusable':response_signature(cfg)==old_response,
                         'target_cache_reusable':target_signature(cfg)==old_target},ensure_ascii=False))
        return 0
    if args.algorithm:
        cfg['optimization']['algorithm']=args.algorithm
        cfg=normalized(cfg)
    if args.command=='report':
        if not args.run_dir:
            parser.error('report requires --run-dir')
        workflow_snapshot(cfg,args.run_dir,resume=True)
        print(json.dumps(write_report(args.run_dir),ensure_ascii=False))
        return 0
    out=Path(args.run_dir).resolve() if args.run_dir else new_run(PROJECT/'results',args.command)
    resume=bool(args.run_dir)
    cfg=workflow_snapshot(cfg,out,resume=resume)
    print(f'Run: {out}',flush=True)
    if args.command=='propagate':
        from .postprocessing import propagate_saved
        try:
            result=propagate_saved(args.nearfield,cfg,out,args.fine_source)
            print('Report: '+result['report'],flush=True)
            return 0
        except Exception as error:
            write_json(out/'workflow_failure.json',{'type':type(error).__name__,'error':str(error)})
            print(f'{type(error).__name__}: {error}',file=sys.stderr)
            write_report(out)
            return 1
    exit_code=0
    try:
        if args.command=='full' and not cfg['locality']['full_sweep']:
            raise ValueError('full requires locality.full_sweep=true in an explicit destination-computer config')
        if args.command=='check':
            result=environment(start_license=False,cfg=cfg)
            write_json(out/'environment.json',result)
            print(json.dumps(result,ensure_ascii=False,indent=2))
        else:
            store=ResponseStore(database_namespace(cfg),response_signature(cfg))
            gate_path=store.directory/gate_filename(cfg)
            gate=None
            if args.command in ('validate','all','full'):
                validation=out/'validation'
                gate=run_validation(cfg,validation,store,resume=resume and (validation/'config_snapshot.json').exists())
                write_json(gate_path,gate)
                if not gate['passed']:
                    exit_code=2
            if args.command=='database' or (args.command in ('all','full') and gate and gate['passed']):
                _gate(gate_path,cfg,production=cfg['locality']['full_sweep'],store=store)
                result=build_responses(cfg,store,enumerate_codes(cfg),out/'database_jobs',resume=resume)
                write_json(out/'database_build.json',result)
            if args.command=='optimize' or (args.command in ('all','full') and gate and gate['passed']):
                result=run_optimization(cfg,store,out,gate_path,resume)
                if result['status']=='missing_responses':
                    exit_code=3
            # Local all's validation stage already builds the bounded research
            # library and real3D comparisons, provided coarse gates succeed.
            if args.command in ('all','full') and gate and not gate['passed']:
                write_json(out/'optimization_skipped.json',{'status':'gate_not_passed',
                           'reason':'有限验证或失败关口禁止生产优化','checks':gate['checks']})
    except Exception as error:
        write_json(out/'workflow_failure.json',{'type':type(error).__name__,'error':str(error)})
        print(f'{type(error).__name__}: {error}',file=sys.stderr)
        exit_code=1
    finally:
        reports=write_report(out)
        print(f'Report: {reports["html"]}',flush=True)
    return exit_code
