"""Solve both actual azimuthal modes, preserving model states on failure."""
from pathlib import Path
import time
import logging
import psutil
from configuration import write_json
from nearfield_export import export_one_mode,combine_exports


def solve_modes(model,cfg,out,export=True):
    out=Path(out); j=model.java; records=[]
    j.study('std1').createAutoSequences('all')
    for tag in j.sol().tags():
        sol=j.sol(tag)
        for child in sol.feature().tags():
            if str(sol.feature(child).getType())=='Stationary':
                station=sol.feature(child)
                if cfg['simulation'].get('constraint_elimination','auto')=='sparse':
                    advanced=[str(st) for st in station.feature().tags()
                              if str(station.feature(st).getType())=='Advanced']
                    if not advanced:
                        tag='constraint_sparse'
                        station.create(tag,'Advanced')
                        advanced=[tag]
                    for st in advanced:
                        station.feature(st).set('nullfun','flspnull')
                for st in station.feature().tags():
                    if str(station.feature(st).getType())=='Direct':
                        direct=station.feature(st)
                        direct.set('linsolver',cfg['simulation']['solver'].lower())
                        direct.set('ooc',cfg['simulation'].get('out_of_core','automatic'))
                        memory=cfg['simulation'].get('solver_memory_mb',0.)
                        if memory>0:
                            direct.set('incore','manual'); direct.set('oocmemory',float(memory))
    for m in (1,-1):
        j.param().set('mode_m',str(m))
        model.save(out/f'SOL_pre_m{m:+d}.mph')
        started=time.perf_counter()
        logging.info('Solving real EWFD m=%+d',m)
        try:
            j.study('std1').run()
            elapsed=time.perf_counter()-started
            solution=j.sol('sol1')
            ndof=int(solution.getSize()[0])
            record={'mode':m,'solve_seconds':elapsed,'degrees_of_freedom':ndof,
                    'field_order':cfg['simulation'].get('electric_field_order',2),
                    'out_of_core':cfg['simulation'].get('out_of_core','automatic'),
                    'solver_memory_mb':cfg['simulation'].get('solver_memory_mb',0.),
                    'constraint_elimination':cfg['simulation'].get('constraint_elimination','auto'),
                    'python_rss_bytes':psutil.Process().memory_info().rss,
                    'system_available_ram_bytes':psutil.virtual_memory().available,'status':'solved'}
            from check_environment import get_server
            server=get_server()
            try:
                proc=psutil.Process(server.process.pid)
                tree=[proc]+proc.children(recursive=True)
                record['comsol_process_tree_rss_bytes_after_solve']=sum(p.memory_info().rss for p in tree)
            except (AttributeError,psutil.Error):
                record['comsol_process_tree_rss_bytes_after_solve']=None
            model.save(out/f'SOL_m{m:+d}.mph')
            records.append(record); write_json(out/'solver_info.json',records)
            if export: export_one_mode(model,cfg,out,m)
            logging.info('Solved m=%+d in %.2f s, DOF=%s',m,elapsed,ndof)
        except Exception as error:
            write_json(out/'solve_failure.json',{'mode':m,'error':str(error),'elapsed_seconds':time.perf_counter()-started})
            model.save(out/f'SOL_failed_m{m:+d}.mph')
            raise
    model.save(out/'SOL.mph')
    return combine_exports(cfg,out) if export else records
