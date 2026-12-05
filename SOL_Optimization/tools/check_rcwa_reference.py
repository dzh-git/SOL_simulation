"""Compare independent 1D RCWA against saved periodic-strip complex fields.

No mph import, model loading, FEM solve, or FEM extraction occurs. Input labels
are preserved. The RCWA arrays are never labeled COMSOL data. Results concern
the saved 2D translational strip, not a 3D radial SOL or production acceptance.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import sys
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solopt.coupling.rcwa1d import RCWA1D
from solopt.configuration import write_json


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _error(predicted, reference):
    return float(np.linalg.norm(predicted-reference)/max(np.linalg.norm(reference), np.finfo(float).tiny))


def _errors(e, h, reference_e, reference_h):
    return {'E': _error(e, reference_e), 'H': _error(h, reference_h)}


def _project_orders(x, fields, q, period):
    """Quadrature estimate from the saved full scan, not a new FEM export."""
    trap = getattr(np, 'trapezoid', np.trapz)
    return trap(fields[:, None, :]*np.exp(1j*q[:, None]*x[None, :]), x, axis=-1)/period


def compare_saved_job(source_job, harmonics, output):
    """Save both grids/order arrays and return auditable, source-labeled rows."""
    source, output = Path(source_job).resolve(), Path(output)
    counts = sorted(set(harmonics))
    if len(counts) < 2 or any(not isinstance(n, int) or n < 1 or n % 2 != 1 or n > 161 for n in counts):
        raise ValueError('Choose at least two odd total harmonic counts, each <=161')
    task_path = source/'task.json'
    task = json.loads(task_path.read_text(encoding='utf8'))
    output.mkdir(parents=True, exist_ok=True)
    case_id = hashlib.sha256(str(source).encode('utf8')).hexdigest()[:10]
    rows = []
    for pol in ('TE', 'TM'):
        field_path = source/f'fields_{pol}.npz'
        with np.load(field_path, allow_pickle=False) as data:
            x, e, h = (np.array(data[key]) for key in ('offset_m', 'E', 'H'))
            scan_x, scan_e, scan_h = (np.array(data[key]) for key in ('scan_x_m', 'scan_E', 'scan_H'))
            metadata = json.loads(str(data['metadata_json']))
            upper = ({key: np.array(data[key]) for key in ('upper_E', 'upper_H', 'upper_z_m')}
                     if all(key in data for key in ('upper_E', 'upper_H', 'upper_z_m')) else None)
        if any(a.shape != (3, len(axis)) for a, axis in ((e,x), (h,x), (scan_e,scan_x), (scan_h,scan_x))):
            raise ValueError('Saved E/H and scan arrays must use the 2D strip (3,N) layout')
        if not all(np.isfinite(a).all() for a in (x,e,h,scan_x,scan_e,scan_h)):
            raise ValueError('Saved strip contains nonfinite data')
        if len(scan_x) < 2 or np.any(np.diff(scan_x) <= 0):
            raise ValueError('Full saved scan must be increasing and span a complete period')
        depth = task['config']['comsol']['extraction_depth_nm']*1e-9
        finest = RCWA1D.from_task(task, pol, counts[-1])
        finest_e, finest_h = finest.fields(scan_x, -depth)
        for n in counts:
            solver = finest if n == counts[-1] else RCWA1D.from_task(task, pol, n)
            if scan_x[-1]-scan_x[0] < solver.period_m*.99 or len(scan_x) <= n:
                raise ValueError('Saved full scan does not span/resolve the requested order projection')
            rcwa_e, rcwa_h = solver.fields(x, -depth)
            dense_e, dense_h = solver.fields(scan_x, -depth)
            orders = solver.order_fields(-depth)
            projected_e = _project_orders(scan_x, scan_e, solver.q_m, solver.period_m)
            projected_h = _project_orders(scan_x, scan_h, solver.q_m, solver.period_m)
            row = {'source_job': str(source), 'source_task_sha256': _sha256(task_path),
                   'source_fields_sha256': _sha256(field_path),
                   'comparison_source': metadata.get('source', 'unknown source label'),
                   'comparison_metadata': metadata,
                   'reference_source': 'Independent Python RCWA1D; NOT COMSOL',
                   'scope': 'normal-incidence lossless 2D periodic translational strip; NOT radial 3D SOL; NOT production validation',
                   'pattern': task['pattern'], 'uniform': task.get('uniform', False),
                   'polarization': pol, 'harmonics_total': n, 'period_m': solver.period_m,
                   'central_errors': _errors(rcwa_e, rcwa_h, e, h),
                   'full_scan_errors': _errors(dense_e, dense_h, scan_e, scan_h),
                   'projected_order_errors': _errors(orders['E'], orders['H'], projected_e, projected_h),
                   'order_projection_method': 'trapezoidal quadrature of saved scan; no new FEM extraction; finite spatial quadrature error remains',
                   'rcwa_convergence_to_finest': _errors(dense_e, dense_h, finest_e, finest_h),
                   'finest_harmonics_total': counts[-1], 'rcwa_power': solver.power,
                   'rcwa_boundary_residual': solver.boundary_residual,
                   'new_COMSOL_solves': 0, 'acceptance_gate_updated': False}
            arrays = dict(x_m=x, rcwa_E=rcwa_e, rcwa_H=rcwa_h,
                          saved_E=e, saved_H=h, scan_x_m=scan_x,
                          rcwa_scan_E=dense_e, rcwa_scan_H=dense_h,
                          saved_scan_E=scan_e, saved_scan_H=scan_h,
                          orders=solver.orders, q_m=solver.q_m,
                          rcwa_order_E=orders['E'], rcwa_order_H=orders['H'],
                          saved_scan_projected_order_E=projected_e,
                          saved_scan_projected_order_H=projected_h,
                          reflected_tangential_E=solver.reflected,
                          transmitted_tangential_E=solver.transmitted,
                          reflected_power_by_order=solver.reflected_power_by_order,
                          transmitted_power_by_order=solver.transmitted_power_by_order)
            if upper:
                ue, uh = solver.fields(x, float(upper['upper_z_m']))
                row['upper_plane_errors'] = _errors(ue, uh, upper['upper_E'], upper['upper_H'])
                arrays.update(rcwa_upper_E=ue, rcwa_upper_H=uh,
                              saved_upper_E=upper['upper_E'], saved_upper_H=upper['upper_H'])
            audit = source/f'power_{pol}.json'
            if audit.is_file():
                row['saved_comparison_power_audit'] = json.loads(audit.read_text(encoding='utf8'))
            filename = f'case_{case_id}_{pol}_N{n}.npz'
            row['raw_arrays'] = filename
            destination = output/filename
            if destination.exists():
                raise FileExistsError('Output exists; use a fresh diagnostic directory')
            np.savez_compressed(destination, **arrays, metadata_json=json.dumps(row))
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-job', nargs='+', required=True,
                        help='Saved periodic planar attempt folder(s), task.json plus fields_TE/TM.npz')
    parser.add_argument('--harmonics', nargs='+', type=int, default=[21,41,61,81],
                        help='Odd TOTAL harmonic counts; bounded at161')
    args = parser.parse_args(argv)
    if len(args.source_job) > 8:
        parser.error('At most eight saved strip jobs per bounded diagnostic')
    root = Path(__file__).resolve().parents[1]/'results'
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output = root/f'rcwa_reference_{stamp}_{uuid.uuid4().hex[:8]}'
    output.mkdir(exist_ok=False)
    rows = []
    try:
        for source in args.source_job:
            rows.extend(compare_saved_job(source, args.harmonics, output))
        summary = {'reference_source': 'Independent Python RCWA1D; NOT COMSOL',
                   'scope': '2D periodic lossless strip only; no radial3D or production acceptance',
                   'new_COMSOL_solves': 0, 'acceptance_gate_updated': False,
                   'command_arguments': vars(args), 'cases': rows}
        write_json(output/'rcwa_comparison.json', summary)
    except Exception as error:
        write_json(output/'failure.json', {'type': type(error).__name__, 'error': str(error),
                                          'completed_cases': rows})
        raise
    print(json.dumps({'run': str(output), 'case_count': len(rows),
                      'summary': str(output/'rcwa_comparison.json')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
