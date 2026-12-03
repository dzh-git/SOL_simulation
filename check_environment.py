"""Discover the installed backend; start only through mph, never a GUI."""
from pathlib import Path
import sys
import platform
import importlib.metadata
import psutil
from configuration import write_json


def start_client(cfg):
    import mph
    mph.option('session',cfg['simulation']['session'])
    return mph.start(cores=cfg['simulation']['cores'],version=cfg['simulation']['comsol_version'])


def run_check(out_dir,cores=2,start=True,cfg=None):
    import mph
    from mph.discovery import backend
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    b=backend(cfg['simulation']['comsol_version'] if cfg else None)
    info={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
          'packages':{name:importlib.metadata.version(name) for name in ['mph','JPype1','numpy','scipy','matplotlib','psutil']},
          'comsol':{k:str(v) for k,v in b.items()},'logical_cpus':psutil.cpu_count(),
          'ram_total_bytes':psutil.virtual_memory().total,'ram_available_bytes':psutil.virtual_memory().available,
          'status':'discovered_not_started'}
    write_json(out/'environment.json',info)
    if start:
        try:
            if cfg:
                client=start_client(cfg)
            else:
                mph.option('session','client-server'); client=mph.start(cores=cores)
            info.update(status='started',licensed_modules=client.modules())
            info['wave_optics_available']='Wave Optics' in info['licensed_modules']
        except Exception as error:
            info.update(status='startup_failed',error=str(error))
            write_json(out/'environment.json',info)
            raise
        write_json(out/'environment.json',info)
    return info
