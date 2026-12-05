"""Discover the installed backend; start only through mph, never a GUI."""
from pathlib import Path
import sys
import platform
import importlib.metadata
import psutil
import atexit
import os
from configuration import write_json

_custom_client=None
_custom_server=None
_custom_signature=None
_cleanup_registered=False


def _cleanup_custom():
    global _custom_client,_custom_server,_custom_signature
    if _custom_client is not None:
        try: _custom_client.disconnect()
        except Exception: pass
    if _custom_server is not None:
        try: _custom_server.stop()
        except Exception: pass
    _custom_client=None; _custom_server=None; _custom_signature=None


def get_server():
    if _custom_server is not None: return _custom_server
    import importlib
    return importlib.import_module('mph.session').server


def start_client(cfg):
    global _custom_client,_custom_server,_custom_signature,_cleanup_registered
    import mph
    import mph.session
    sim=cfg['simulation']; mode=sim.get('assembly_memory_mode','default')
    signature=(sim['comsol_version'],sim['cores'],mode)
    if _custom_client is not None:
        if signature!=_custom_signature:
            raise RuntimeError('Session launch options changed; use a fresh Python process')
        return _custom_client
    if mode!='default':
        if mph.session.client is not None:
            raise RuntimeError('Assembly startup option requires a fresh Python process')
        scratch=Path(__file__).resolve().parent/'results'/'comsol_tmp'
        scratch.mkdir(parents=True,exist_ok=True)
        os.environ.setdefault('COMSOL_TMPDIR',str(scratch))
        _custom_server=mph.Server(cores=sim['cores'],version=sim['comsol_version'],arguments=['-memoptassem',mode])
        try:
            _custom_client=mph.Client(version=sim['comsol_version'],port=_custom_server.port)
        except Exception:
            _custom_server.stop(); _custom_server=None
            raise
        _custom_signature=signature
        if not _cleanup_registered:
            atexit.register(_cleanup_custom); _cleanup_registered=True
        return _custom_client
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
