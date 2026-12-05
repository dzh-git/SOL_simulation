"""Persistent command-line stages; propagation/analysis never start COMSOL."""
from pathlib import Path
import argparse
import datetime
import uuid
import json
import logging
import sys
from configuration import load_config,write_json,normalize_optional_defaults

ROOT=Path(__file__).resolve().parent


def resolve_run_config(out,config_path=None):
    out=Path(out); snapshot=out/'config_snapshot.json'; post=out/'postprocess_config.json'
    cfg=load_config(config_path or (post if post.exists() else snapshot if snapshot.exists() else ROOT/'config.json'))
    if snapshot.exists():
        old=normalize_optional_defaults(json.loads(snapshot.read_text(encoding='utf-8')))
        if any(old[k]!=cfg[k] for k in ('geometry','materials','illumination','simulation')):
            raise ValueError('Saved run physics differs from --config. Create a new --run-dir for any COMSOL changes')
        write_json(post,cfg)
    else:
        write_json(snapshot,cfg)
    return cfg


def new_run(root=ROOT/'results',prefix='run'):
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    out=Path(root)/f'{prefix}_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}'
    out.mkdir(parents=True,exist_ok=False)
    return out


def run_case(client,cfg,out,postprocess=True):
    from comsol_builder import build_model
    from comsol_solver import solve_modes
    from vector_asm import propagate_run
    from analysis import analyze_run
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    write_json(out/'config_snapshot.json',cfg)
    model=build_model(client,cfg,out)
    try:
        flux=solve_modes(model,cfg,out)
        if postprocess:
            propagate_run(out,cfg); analyze_run(out,cfg)
        return flux
    finally:
        client.remove(model)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['check','build','solve','export','propagate','analyze','validate','all'],default='all')
    parser.add_argument('--config',type=Path,help='Defaults to run snapshot for existing runs, otherwise config.json')
    parser.add_argument('--run-dir',type=Path,help='Explicit existing/new output directory; never changes saved solver physics')
    parser.add_argument('--validation-level',choices=['offline','baseline','full'],default='full')
    args=parser.parse_args(argv)
    if args.run_dir:
        out=args.run_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    elif args.stage in ('solve','export','propagate','analyze'):
        latest=ROOT/'results'/'latest_run.txt'
        if not latest.exists(): parser.error('Specify --run-dir or first run build/all')
        out=Path(latest.read_text(encoding='utf-8').strip())
    else:
        out=new_run(prefix='validation' if args.stage=='validate' else 'run')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(out/'simulation.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)],force=True)
    cfg=resolve_run_config(out,args.config)
    logging.info('Stage %s; output %s; case %s',args.stage,out,cfg['case_label'])
    try:
        if args.stage=='validate':
            from validation import validate
            validate(cfg,out,args.validation_level)
        elif args.stage=='propagate':
            from vector_asm import propagate_run
            propagate_run(out,cfg)
        elif args.stage=='analyze':
            from analysis import analyze_run
            analyze_run(out,cfg)
        else:
            from check_environment import start_client,run_check
            from comsol_builder import build_model
            from comsol_solver import solve_modes
            from nearfield_export import export_one_mode,combine_exports
            if args.stage in ('check','all'):
                run_check(out,cfg=cfg)
            client=start_client(cfg)
            if args.stage=='check':
                # Uniform-medium actual EWFD smoke solve, complex export and .mph persistence.
                import copy
                smoke=copy.deepcopy(cfg)
                smoke['case_label']='UNIFORM_SMOKE_TEST'
                smoke['geometry']['binary_pattern']='0'*len(smoke['geometry']['binary_pattern'])
                smoke['materials']['substrate_n']=smoke['materials']['incident_n']
                smoke['materials']['substrate_k']=0
                run_case(client,smoke,out/'smoke',postprocess=False)
            if args.stage in ('build','all'):
                model=build_model(client,cfg,out)
                if args.stage=='all':
                    solve_modes(model,cfg,out)
                    from vector_asm import propagate_run
                    from analysis import analyze_run
                    propagate_run(out,cfg); analyze_run(out,cfg)
                client.remove(model)
            elif args.stage=='solve':
                model=client.load(out/'SOL_pre_solve.mph')
                solve_modes(model,cfg,out,export=False); client.remove(model)
            elif args.stage=='export':
                for m in (1,-1):
                    model=client.load(out/f'SOL_m{m:+d}.mph')
                    export_one_mode(model,cfg,out,m); client.remove(model)
                combine_exports(cfg,out)
        write_json(out/f'stage_{args.stage}_status.json',{'stage':args.stage,'status':'completed','case_label':cfg['case_label']})
        if args.stage in ('build','all'):
            (ROOT/'results').mkdir(exist_ok=True)
            (ROOT/'results'/'latest_run.txt').write_text(str(out),encoding='utf-8')
        logging.info('Finished stage %s',args.stage)
    except Exception as error:
        logging.exception('Stage failed')
        write_json(out/f'stage_{args.stage}_status.json',{'stage':args.stage,'status':'failed','error':str(error)})
        raise
    return 0


if __name__=='__main__':
    sys.exit(main())
