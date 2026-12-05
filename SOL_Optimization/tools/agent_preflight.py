"""Fresh-machine inventory and optional resource-only configuration; never solves."""
from pathlib import Path
import argparse
import datetime
import importlib.util
import json
import os
import platform
import sys
import uuid


def propose_resources(available_gb, physical_cores):
    import math
    if not math.isfinite(available_gb) or available_gb < 2:
        raise MemoryError('At least2 GB currently available RAM is needed to prepare a bounded worker budget')
    reserve=min(4.,max(1.,available_gb*.15))
    worker=min(32.,(available_gb-reserve)*.75)
    return {'max_worker_rss_gb':round(worker,3),'reserve_ram_gb':round(reserve,3),
            'max_array_gb':round(min(24.,available_gb*.6),3),
            'cores':min(4,max(1,int(physical_cores or 1)))}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-config',action='store_true',help='Write a new production profile changing only measured runtime resources')
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[1]
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    status_path=root/'PROJECT_STATUS.json'
    status=json.loads(status_path.read_text(encoding='utf8')) if status_path.is_file() else {'state':'status file unavailable'}
    packages={name:importlib.util.find_spec(name) is not None for name in ('mph','jpype','numpy','scipy','matplotlib','h5py','psutil','pytest')}
    result={'checked_at':now.isoformat(),'host':platform.platform(),'python':sys.version,
            'project_root':str(root),'packages_found':packages,'project_state':status,
            'solver_started':False,'production_authorized':False,
            'next_commands':['python -X utf8 -m pytest -q','python -X utf8 run.py check --config configs/production.json'],
            'next_instruction':'Read AGENT_START_HERE.md. Resolve failed physics validation before production optimization.'}
    try:
        import psutil
        memory=psutil.virtual_memory()
        resources=propose_resources(memory.available/1e9,psutil.cpu_count(logical=False))
        result.update(ram_total_gb=memory.total/1e9,ram_available_gb=memory.available/1e9,recommended_resources=resources)
    except (ImportError,MemoryError) as error:
        result['resource_error']=str(error)
    if packages['mph']:
        try:
            from mph.discovery import backend
            result['comsol_discovery']={key:str(value) for key,value in backend('6.4').items()}
        except Exception as error:
            result['comsol_discovery_error']=str(error)
    if args.prepare_config:
        if 'recommended_resources' not in result:
            parser.error('Cannot prepare a worker budget: '+result.get('resource_error','unavailable'))
        cfg=json.loads((root/'configs/production.json').read_text(encoding='utf-8-sig'))
        resource_values=dict(result['recommended_resources'])
        cfg['comsol']['cores']=resource_values.pop('cores')
        cfg['resources'].update(resource_values)
        target=root/'configs'/f'destination_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}.json'
        target.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        result['prepared_configuration']=str(target)
        result['next_instruction']='New runtime budget only; no physics gate passed. Follow AGENT_START_HERE.md before running full.'
    out=root/'results'/f'agent_preflight_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}'
    out.mkdir(parents=True,exist_ok=False)
    (out/'preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'preflight':str(out/'preflight.json'),'solver_started':False,
                      'prepared_configuration':result.get('prepared_configuration'),
                      'ram_available_gb':result.get('ram_available_gb'),
                      'next_instruction':result['next_instruction']},ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
