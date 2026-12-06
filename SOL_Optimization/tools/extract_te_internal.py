"""Read-only, guarded Gauss extraction inside the retained 50 nm TE strip.

Loads an existing solved MPH using mph client-server. Creates only temporary
result interpolation nodes, removes them, and never solves or saves the model.
Both integration settings share 128 axial cells and avoid every material edge.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import psutil

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from solopt.configuration import signature, write_json
from solopt.comsol_backend.worker import new_run
from solopt.response_database.store import file_hash

VARIANT = 'full_field_2d_periodic_ports_all_propagating_modes'
SETTINGS = [('coarse', 128, 2), ('fine', 256, 4)]


def quadrature_grid(nx, nq):
    """Gauss-Legendre x integral and independent within-cell z integrals."""
    if (nx, nq) not in [(128, 2), (256, 4)]:
        raise ValueError('Use only authorized coarse (128,2) or fine (256,4) setting')
    gx, wx = np.polynomial.legendre.leggauss(nx)
    gz, wz = np.polynomial.legendre.leggauss(nq)
    edges = np.linspace(0., 150e-9, 129)
    dz = np.diff(edges)
    return {'x_quad_m': gx * 25e-9, 'weights_x_m': wx * 25e-9,
            'z_edges_m': edges,
            'z_quad_m': (edges[:-1, None] + edges[1:, None]) / 2 + dz[:, None] / 2 * gz,
            'weights_z_m': dz[:, None] / 2 * wz[None, :]}


def physical_fields(native):
    native = np.asarray(native, dtype=complex)
    if native.shape[0] != 6:
        raise ValueError('All six complex native E/H components are required')
    sign = np.array([1., -1., 1., 1., -1., 1.]).reshape((6,) + (1,) * (native.ndim - 1))
    return native[[0, 2, 1, 3, 5, 4]] * sign


def source_contract(source):
    source = Path(source)
    task, cfg, stats = [json.loads((source / name).read_text(encoding='utf-8-sig'))
                        for name in ('task.json', 'config_snapshot.json', 'mesh_info.json')]
    if (task.get('pattern') != '010' or task.get('kind') != 'planar' or task.get('uniform')
        or task.get('diagnostic_source', {}).get('polarization') != 'TE'
        or task['diagnostic_source'].get('variant') != VARIANT):
        raise ValueError('Require the saved 010 physical TE full-field periodic-port source')
    if signature(cfg) != signature(task['config']):
        raise ValueError('Saved task and original configuration snapshot differ')
    p, g, s = cfg['physics'], cfg['geometry'], cfg['comsol']
    if (stats['dimension'] != 2 or stats.get('field_order') != 3
        or not np.isclose(stats['width_m'], 200e-9, rtol=1e-12, atol=0)
        or stats.get('excitation') != VARIANT):
        raise ValueError('Require original 200 nm periodic 2D order3 mesh')
    if (p['wavelength_nm'] != 405. or p['incident_n'] != 1.
        or p['ring_n'] != 2.544217266837 or p['substrate_n'] != p['ring_n']
        or p['ring_kappa'] != 0. or p['substrate_kappa'] != 0.
        or p['amplitude_V_per_m'] != 1. or g['cell_width_nm'] != 50.
        or g['ring_height_nm'] != 150. or s['version'] != '6.4'):
        raise ValueError('Require fixed lossless 405 nm GaN 50x150 nm source')
    return task, cfg, stats


def actual_geometry_audit(model, cfg, stats):
    """Read saved geometry/materials and evaluated epsilon; do not rebuild."""
    from solopt.comsol_backend.diagnostics import expression_values
    c = model.java.component('comp1')
    ring = c.geom('geom1').feature('ring0')
    pos = np.asarray(ring.getDoubleArray('pos'), float)
    size = np.asarray(ring.getDoubleArray('size'), float)
    if not (np.allclose(pos, [-25e-9, 0.], rtol=0, atol=1e-20)
            and np.allclose(size, [50e-9, 150e-9], rtol=0, atol=1e-20)):
        raise ValueError(f'Actual saved ring0 geometry mismatch: {pos}, {size}')
    selections = {tag: list(map(int, c.selection(tag).entities()))
                  for tag in ('ring_domains', 'physical_domains', 'geom1_substrate_dom')}
    materials = {}
    for tag in c.material().tags():
        m = c.material(str(tag))
        materials[str(tag)] = {'domains': list(map(int, m.selection().entities())),
                             'epsilon_expression': list(map(str, m.propertyGroup('def').getStringArray('relpermittivity')))}
    x, z = np.meshgrid(np.array([-24., 0., 24.]) * 1e-9, np.array([1., 75., 149.]) * 1e-9)
    coords = np.array([x.ravel(), z.ravel()])
    expressions = {}
    for expr in ('ewfd.epsilonrxx', 'ewfd.epsilonryy', 'ewfd.epsilonrzz', 'dom', 'freq', 'ewfd.k0'):
        values = expression_values(model, coords, expr)
        expressions[expr] = {'real': values.real.tolist(), 'imag': values.imag.tolist()}
        if expr.startswith('ewfd.epsilonr'):
            np.testing.assert_allclose(values, cfg['physics']['ring_n'] ** 2, rtol=1e-12, atol=1e-13)
        if expr == 'dom' and not set(values.real.astype(int)).issubset(set(selections['ring_domains'])):
            raise ValueError('Internal probes do not lie in saved relief material domain')
    solve_for = str(c.physics('ewfd').prop('BackgroundField').getString('SolveFor'))
    if solve_for != 'fullField':
        raise ValueError('Require the retained repaired fullField solution')
    if int(c.mesh('mesh1').getNumElem()) != stats['elements']:
        raise ValueError('Saved mesh element count differs from source mesh_info.json')
    return {'ring0_type': str(ring.getType()), 'native_pos_m': pos.tolist(), 'native_size_m': size.tolist(),
            'physical_relief_bounds_m': {'x': [-25e-9, 25e-9], 'z': [0., 150e-9]},
            'domain_selections': selections, 'materials': materials, 'SolveFor': solve_for,
            'probe_native_coordinates_m': coords.tolist(), 'probe_expressions': expressions,
            'element_count': stats['elements']}


def mesh_fingerprint(model):
    """Hash actual saved mesh vertices, connectivity and entity associations."""
    mesh = model.java.component('comp1').mesh('mesh1')
    digest = hashlib.sha256()
    rows = []

    def add(label, values, dtype):
        data = np.ascontiguousarray(values, dtype=dtype)
        digest.update(label.encode('utf8'))
        digest.update(str(data.shape).encode('ascii'))
        digest.update(data.tobytes())
        rows.append({'name': label, 'shape': list(data.shape), 'dtype': str(data.dtype)})

    add('vertices_m', mesh.getVertex(), '<f8')
    for element in sorted(map(str, mesh.getTypes())):
        add(element + '_connectivity', mesh.getElem(element), '<i8')
        add(element + '_entities', mesh.getElemEntity(element), '<i8')
    return {'sha256': digest.hexdigest(), 'definition': 'ordered labels/shapes/LE f64 vertices/LE i64 connectivity and entities', 'arrays': rows}


def worker(request_path):
    from solopt.comsol_backend.model import start_server, interpolate
    request = json.loads(Path(request_path).read_text(encoding='utf8'))
    out, source = Path(request['out']), Path(request['source'])
    task, cfg, stats = source_contract(source)
    model_path = source / 'solved_TE.mph'
    before = file_hash(model_path)
    client = server = model = None
    report = {'new_COMSOL_solves': 0, 'original_model_saved': False, 'source_model': str(model_path),
              'source_model_sha256_before': before, 'source_hashes': request['source_hashes'],
              'field_type': 'COMSOL actual complex total E/H, no phase or amplitude fitting',
              'component_basis': 'physical x,y,z', 'native_to_physical': '(Fx,-Fz,Fy)',
              'TE_identity': 'physical Ey=-native ewfd.Ez', 'time_factor': 'exp(+i omega t)',
              'passive_index': 'n-i*kappa', 'new_FEM_solve_count': 0, 'grids': [],
              'source_power_audit': json.loads((source / 'power_TE.json').read_text(encoding='utf8'))}
    try:
        if before != request['source_hashes']['solved_TE.mph']:
            raise ValueError('Original MPH changed between parent and extraction worker')
        client, server = start_server(cfg)
        model = client.load(model_path)
        report['geometry_material_audit'] = actual_geometry_audit(model, cfg, stats)
        report['actual_mesh_fingerprint'] = mesh_fingerprint(model)
        write_json(out / 'geometry_material_mesh.json', {k: report[k] for k in ('geometry_material_audit', 'actual_mesh_fingerprint')})
        for label, nx, nq in SETTINGS:
            grid = quadrature_grid(nx, nq)
            x = grid['x_quad_m']
            z = grid['z_quad_m']
            zz = np.broadcast_to(z[:, :, None], (128, nq, nx)).ravel()
            xx = np.broadcast_to(x[None, None, :], (128, nq, nx)).ravel()
            values = np.empty((6, xx.size), dtype=np.complex128)
            batch = int(request['batch_points'])
            for start in range(0, xx.size, batch):
                stop = min(xx.size, start + batch)
                values[:, start:stop] = physical_fields(interpolate(model, np.array([xx[start:stop], zz[start:stop]])))
                print(f'{label}: {stop}/{xx.size} internal points', flush=True)
            values = values.reshape(6, 128, nq, nx)
            metadata = {k: report[k] for k in ('field_type', 'component_basis', 'native_to_physical', 'TE_identity', 'time_factor', 'passive_index')}
            metadata.update(source='COMSOL saved solution; read-only mph/Java extraction', source_model=str(model_path),
                            source_model_sha256=before, source_hashes=request['source_hashes'],
                            actual_mesh_sha256=report['actual_mesh_fingerprint']['sha256'],
                            new_COMSOL_solves=0, quadrature_setting=label, z_cells=128, x_points=nx, z_gauss_per_cell=nq,
                            array_axes='component(x,y,z), axial_cell, axial_Gauss_point, x_Gauss_point',
                            quadrature='Gauss-Legendre; full strip-width weights and per-cell axial weights in SI; endpoints excluded')
            path = out / f'internal_{label}.npz'
            np.savez_compressed(path, **grid, COMSOL_E=values[:3], COMSOL_H=values[3:], metadata_json=json.dumps(metadata))
            report['grids'].append({'setting': label, 'file': path.name, 'sha256': file_hash(path),
                                    'E_H_each_shape': list(values[:3].shape), 'points': int(xx.size),
                                    'x_weight_sum_m': float(grid['weights_x_m'].sum()),
                                    'max_axial_weight_sum_error_m': float(abs(grid['weights_z_m'].sum(axis=1) - np.diff(grid['z_edges_m'])).max()),
                                    'nonfinite_count': int((~np.isfinite(values)).sum()),
                                    'max_abs_E_components_V_per_m': abs(values[:3]).max(axis=(1, 2, 3)).tolist(),
                                    'max_abs_H_components_A_per_m': abs(values[3:]).max(axis=(1, 2, 3)).tolist()})
        client.remove(model)
        model = None
        report['extraction_completed'] = True
    except Exception as exc:
        write_json(out / 'failure.json', {'type': type(exc).__name__, 'error': str(exc), 'new_COMSOL_solves': 0})
        raise
    finally:
        try:
            if client is not None:
                client.disconnect()
        finally:
            if server is not None:
                server.stop()
            after = file_hash(model_path)
            report.update(source_model_sha256_after=after, original_model_unchanged=(before == after))
            write_json(out / 'extraction.json', report)
            if before != after:
                raise RuntimeError('Original MPH file changed during read-only extraction')


def guarded_run(out, request):
    started = time.monotonic()
    samples, aborted = [], None
    with (out / 'console.log').open('w', encoding='utf8') as stream:
        proc = subprocess.Popen([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), '--_worker', str(request)],
                                stdout=stream, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        write_json(out / 'active_worker.json', {'pid': proc.pid})
        try:
            while proc.poll() is None:
                try:
                    tree = [psutil.Process(proc.pid)] + psutil.Process(proc.pid).children(recursive=True)
                except psutil.Error:
                    tree = []
                rss = 0
                for child in tree:
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        pass
                available = psutil.virtual_memory().available
                elapsed = time.monotonic() - started
                samples.append([elapsed, rss, available])
                if rss > 5.5e9 or available < 1.5e9 or elapsed > 1200:
                    aborted = 'process_tree_RSS_above_5.5GB' if rss > 5.5e9 else ('system_available_below_1.5GB' if available < 1.5e9 else 'time_above_20min')
                    break
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                try:
                    for child in reversed(psutil.Process(proc.pid).children(recursive=True)):
                        try:
                            child.kill()
                        except psutil.Error:
                            pass
                    proc.kill()
                except psutil.Error:
                    pass
            proc.wait()
    np.savetxt(out / 'resources.csv', samples, delimiter=',', header='seconds,tree_rss_bytes,system_available_bytes')
    execution = {'exit_code': proc.returncode, 'aborted': aborted,
                 'sampled_peak_rss_bytes': max((s[1] for s in samples), default=0),
                 'minimum_system_available_bytes': min((s[2] for s in samples), default=0),
                 'seconds': time.monotonic() - started, 'new_COMSOL_solves': 0,
                 'limits': {'max_tree_RSS_bytes': 5.5e9, 'min_system_available_bytes': 1.5e9, 'max_seconds': 1200}}
    write_json(out / 'execution.json', execution)
    return execution


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-job', default=str(PROJECT / 'results/te_source_repair_20261206_091449_2350f05b'))
    parser.add_argument('--output-root', default=str(PROJECT / 'results'))
    parser.add_argument('--batch-points', type=int, default=8192)
    parser.add_argument('--_worker', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._worker:
        worker(args._worker)
        return 0
    if not 1 <= args.batch_points <= 8192:
        raise ValueError('Batch size must be 1..8192 points')
    source = Path(args.source_job).resolve()
    source_contract(source)
    inputs = ('solved_TE.mph', 'task.json', 'config_snapshot.json', 'mesh_info.json', 'power_TE.json', 'port_settings.json', 'diagnostics.json')
    hashes = {name: file_hash(source / name) for name in inputs}
    evidence = json.loads((source / 'diagnostics.json').read_text(encoding='utf8'))
    if not evidence.get('passed') or evidence['source_model_sha256'] != hashes['solved_TE.mph']:
        raise ValueError('Require original passing source diagnostics bound to this MPH hash')
    out = new_run(Path(args.output_root).resolve(), 'te_internal_extraction')
    print('Run:', out, flush=True)
    # Byte-for-byte copies preserve solved snapshot, never rewrite its configuration.
    for name in ('task.json', 'config_snapshot.json', 'mesh_info.json', 'power_TE.json', 'port_settings.json'):
        shutil.copyfile(source / name, out / ('source_' + name))
    request = {'source': str(source), 'out': str(out), 'source_hashes': hashes, 'new_COMSOL_solves': 0,
               'batch_points': args.batch_points, 'tool_sha256': file_hash(Path(__file__).resolve()),
               'runtime': {'python': sys.version, 'executable': sys.executable},
               'settings': [{'label': a, 'x_points': b, 'z_cells': 128, 'z_gauss_per_cell': c} for a, b, c in SETTINGS]}
    write_json(out / 'request.json', request)
    execution = guarded_run(out, out / 'request.json')
    after = file_hash(source / 'solved_TE.mph')
    write_json(out / 'model_integrity.json', {'source_model': str(source / 'solved_TE.mph'), 'before_sha256': hashes['solved_TE.mph'],
                                            'after_sha256': after, 'unchanged': after == hashes['solved_TE.mph'], 'new_COMSOL_solves': 0})
    if execution['exit_code'] or execution['aborted']:
        raise RuntimeError(f'Extraction failed; inspect {out / "console.log"}')
    if after != hashes['solved_TE.mph']:
        raise RuntimeError('Original MPH hash changed')
    print(json.dumps({'out': str(out), 'new_COMSOL_solves': 0, 'original_model_unchanged': True}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
