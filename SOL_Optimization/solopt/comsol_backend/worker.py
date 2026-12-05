"""Sequential, isolated COMSOL jobs with immutable snapshots and RAM guards."""
from pathlib import Path,PureWindowsPath
import datetime
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
import psutil
from ..configuration import write_json, normalized, signature


def new_run(root, label):
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    path = Path(root)/(label+'_'+stamp+'_'+uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def environment(start_license=False, cfg=None):
    from mph.discovery import backend
    from ..configuration import default_config
    cfg = cfg or default_config()
    result = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
              'cpu_logical': psutil.cpu_count(), 'cpu_physical': psutil.cpu_count(logical=False),
              'ram_total_bytes': psutil.virtual_memory().total,
              'ram_available_bytes': psutil.virtual_memory().available,
              'disk_free_bytes': shutil.disk_usage(Path.cwd()).free,
              'packages': {name: importlib.metadata.version(name)
                           for name in ('mph', 'JPype1', 'numpy', 'scipy', 'matplotlib', 'h5py', 'psutil')},
              'comsol': {key: str(value) for key, value in backend(cfg['comsol']['version']).items()},
              'license_status': 'not_retested'}
    if start_license:
        from .model import start_server
        client, server = start_server(cfg)
        try:
            result['licensed_modules'] = list(client.modules())
            result['license_status'] = 'Wave Optics' in result['licensed_modules']
        finally:
            client.disconnect()
            server.stop()
    return result


def prepare_attempt(cfg, directory, kind, pattern, uniform=False, resume=False):
    """Never reuse a model filename after interruption; attempts are append-only."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    task = {'config': normalized(cfg), 'kind': kind, 'pattern': pattern, 'uniform': uniform}
    snapshot = directory/'task.json'
    if snapshot.exists():
        existing = json.loads(snapshot.read_text(encoding='utf-8'))
        if signature(existing) != signature(task):
            raise ValueError('Task snapshot mismatch; use a new run directory')
        if not resume:
            raise FileExistsError('Existing task requires explicit resume')
    else:
        write_json(snapshot, task)
    attempt = new_run(directory, 'attempt')
    attempt_task = attempt/'task.json'
    write_json(attempt_task, task)
    return attempt, attempt_task


def run_task(cfg, directory, kind, pattern, uniform=False, resume=False):
    directory = Path(directory)
    task = {'config': normalized(cfg), 'kind': kind, 'pattern': pattern, 'uniform': uniform}
    snapshot = directory/'task.json'
    if snapshot.exists():
        existing = json.loads(snapshot.read_text(encoding='utf-8'))
        if signature(existing) != signature(task):
            raise ValueError('Task snapshot mismatch; use a new run directory')
        if not resume:
            raise FileExistsError('Existing task requires explicit resume')
        if (directory/'completed.json').exists():
            completed=json.loads((directory/'completed.json').read_text(encoding='utf-8'))
            historical=completed.get('artifact_directory')
            relative=completed.get('artifact_relative_directory') or (PureWindowsPath(historical).name if historical and '\\' in historical else Path(historical).name if historical else '.')
            local=(directory/relative).resolve()
            if not local.is_relative_to(directory.resolve()) or not local.is_dir():
                raise ValueError('Local completed artifact missing; restore the complete job/attempt directory')
            completed['original_artifact_directory']=historical
            completed['artifact_directory']=str(local)
            return completed
    attempt, attempt_task = prepare_attempt(cfg, directory, kind, pattern, uniform, resume)
    project = Path(__file__).resolve().parents[2]
    command = [sys.executable, '-X', 'utf8', str(project/'run.py'), '_worker', '--task', str(attempt_task.resolve())]
    started = time.perf_counter()
    samples, aborted, peak = [], None, 0
    with (attempt/'console.log').open('a', encoding='utf-8') as stream:
        proc = subprocess.Popen(command, cwd=project, stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        write_json(attempt/'active_worker.json', {'pid': proc.pid, 'task': str(attempt_task.resolve())})
        while proc.poll() is None:
            rss = 0
            try:
                tree = [psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True)
                rss = sum(p.memory_info().rss for p in tree if p.is_running())
            except psutil.Error:
                pass
            available = psutil.virtual_memory().available
            peak = max(peak, rss)
            samples.append((time.perf_counter()-started, rss, available))
            if rss > cfg['resources']['max_worker_rss_gb']*1e9 or available < cfg['resources']['reserve_ram_gb']*1e9:
                aborted = 'resource_limit'
                try:
                    descendants = psutil.Process(proc.pid).children(recursive=True)
                    for child in reversed(descendants):
                        try:
                            child.kill()
                        except psutil.Error:
                            pass
                    proc.kill()
                except psutil.Error:
                    pass
                break
            time.sleep(.5)
        proc.wait()
    with (attempt/'resource_monitor.csv').open('w', encoding='utf-8') as stream:
        stream.write('elapsed_s,process_tree_rss_bytes,system_available_bytes\n')
        for values in samples:
            stream.write(','.join(map(str, values))+'\n')
    record = {'exit_code': proc.returncode, 'seconds': time.perf_counter()-started,
              'sampled_peak_rss_bytes': peak, 'status': aborted or ('completed' if proc.returncode == 0 else 'failed')}
    write_json(attempt/'execution.json', record)
    write_json(directory/'latest_attempt.json', {'directory': str(attempt.resolve()), **record})
    if proc.returncode or aborted:
        raise RuntimeError(f'COMSOL task {record["status"]}; inspect {attempt / "console.log"}')
    completed = json.loads((attempt/'completed.json').read_text(encoding='utf-8'))
    completed['artifact_directory'] = str(attempt.resolve())
    completed['artifact_relative_directory'] = attempt.name
    write_json(directory/'completed.json', completed)
    return completed


def execute_worker(task_path):
    from .model import start_server, build_model, solve, export_solution
    task_path = Path(task_path)
    task = json.loads(task_path.read_text(encoding='utf-8'))
    cfg, out = task['config'], task_path.parent
    client, server = start_server(cfg)
    try:
        model, stats = build_model(client, cfg, out, task['kind'], task['pattern'], task['uniform'])
        records, audits = [], {}
        for pol in (('TM',) if stats['dimension'] == 3 else ('TE', 'TM')):
            records.append(solve(model, cfg, out, pol, stats['dimension']))
            _, audits[pol] = export_solution(model, cfg, out, stats, pol)
        write_json(out/'completed.json', {'source': 'COMSOL', 'kind': task['kind'],
                                         'stats': stats, 'solves': records, 'power_audits': audits})
        client.remove(model)
    except Exception as error:
        write_json(out/'failure.json', {'type': type(error).__name__, 'error': str(error)})
        raise
    finally:
        client.disconnect()
        server.stop()
