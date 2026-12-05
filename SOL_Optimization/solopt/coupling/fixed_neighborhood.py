"""A bounded identifiability test for a fixed nine-bit, K=4 local predictor.

This module performs no COMSOL operations. Input fields retain their original
complex amplitude and phase. Synthetic unit-test fields are not solver data.
"""
import math
import numpy as np
from ..configuration import normalized
from ..comsol_backend.background import Z0


def make_plan(cfg, pattern='01000111110000010'):
    cfg = normalized(cfg)
    if cfg['comsol']['supercell_cells'] != 17 or cfg['locality']['reference_cells'] != 17:
        raise ValueError('This bounded diagnostic requires the existing fixed 17-cell supercell/reference')
    if cfg['geometry']['period_um'] > cfg['locality']['validation_period_um']:
        raise ValueError('This diagnostic accepts only small validation profiles')
    if len(pattern) != 17 or set(pattern) - {'0', '1'}:
        raise ValueError('A full 17-bit binary pattern is required')
    other = ''.join(bit if 4 <= i <= 12 else str(1-int(bit)) for i, bit in enumerate(pattern))
    dr = cfg['si']['cell_width_m']
    guard = cfg['comsol']['guard_nm']*1e-9
    amplitude = cfg['physics']['amplitude_V_per_m']
    return {
        'schema': 1, 'diagnostic': 'fixed_K4_outer_only_completion',
        'scope': '2D translational periodic strip; not a 3D radial or 160um SOL result',
        'patterns': [pattern, other], 'half_width': 4, 'fixed_local_code': pattern[4:13],
        'center_index_zero_based': 8, 'fixed_indices_zero_based': list(range(4, 13)),
        'changed_indices_zero_based': [0, 1, 2, 3, 13, 14, 15, 16],
        'geometry': {'cell_width_m': dr, 'encoded_width_m': 17*dr,
                     'zero_guard_each_side_m': guard, 'actual_periodic_width_m': 17*dr+2*guard,
                     'encoded_interval_m': [-8.5*dr, 8.5*dr],
                     'fixed_neighborhood_interval_m': [-4.5*dr, 4.5*dr],
                     'target_interval_m': [-.5*dr, .5*dr],
                     'extraction_physical_z_m': -cfg['si']['extraction_depth_m'],
                     'relief_height_m': cfg['si']['height_m'],
                     'substrate_depth_before_PML_m': cfg['comsol']['substrate_depth_nm']*1e-9,
                     'PML_each_end_m': cfg['comsol']['pml_nm']*1e-9,
                     'zero_bit': 'overlying relief removed; substrate retained'},
        'scales': {'E0_V_per_m': amplitude,
                   'H0_A_per_m': amplitude*cfg['physics']['incident_n']/Z0,
                   'normalization': 'same incident E0/H0 for both structures; no fitted phase or amplitude'},
        'tolerances': {'individual_fixed_scale_field_error': .01,
                       'pair_difference_exclusion_threshold': .02,
                       'existing_numerical_tolerance': cfg['locality']['numerical_tolerance']},
        'budget': {'maximum_structure_tasks': 2, 'polarizations_per_structure': ['TE', 'TM'],
                   'maximum_new_polarization_solves': 4, 'execution': 'sequential guarded run_task only'},
        'production_authorized': False,
    }


def _validate_fields(fields):
    x = np.asarray(fields['offset_m'])
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError('Central sample grid must be nonempty, finite and increasing')
    for key in ('E', 'H'):
        value = np.asarray(fields[key])
        if value.shape != (3, len(x)) or not np.iscomplexobj(value):
            raise ValueError('All three complex E/H components are required on the same grid')
        if not np.all(np.isfinite(value)):
            raise ValueError('Complex fields must be finite')
    return x


def central_cell(fields, cell_width_m):
    """Pure array slicing at physical x in [-dr/2, dr/2); no interpolation."""
    x = _validate_fields(fields)
    if not math.isfinite(cell_width_m) or cell_width_m <= 0:
        raise ValueError('Cell width must be finite and positive')
    keep = (x >= -cell_width_m/2) & (x < cell_width_m/2)
    if not np.any(keep):
        raise ValueError('Grid contains no central-cell sample')
    return {'offset_m': x[keep].copy(),
            'E': np.asarray(fields['E'])[:, keep].copy(),
            'H': np.asarray(fields['H'])[:, keep].copy()}


def _metrics(a, b, scale):
    delta = b-a
    count = a.shape[1]
    vector_difference = np.linalg.norm(delta, axis=0)
    rms = float(np.linalg.norm(delta)/(math.sqrt(count)*scale))
    peak = float(vector_difference.max()/scale)
    common_l2 = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)))
    common_peak = max(float(np.linalg.norm(a, axis=0).max()), float(np.linalg.norm(b, axis=0).max()))
    return {
        'fixed_incident_vector_l2': rms, 'fixed_incident_vector_peak': peak,
        'component_fixed_incident_rms': (np.linalg.norm(delta, axis=1)/(math.sqrt(count)*scale)).tolist(),
        'component_fixed_incident_peak': (np.abs(delta).max(axis=1)/scale).tolist(),
        'pair_common_norm_relative_l2': float(np.linalg.norm(delta)/common_l2) if common_l2 else 0.,
        'pair_global_vector_peak_relative': float(vector_difference.max()/common_peak) if common_peak else 0.,
        'triangle_bound': {
            'metric': 'fixed incident scale vector RMS L2',
            'at_least_one_error_lower_bound': rms/2,
            'incompatible_with_one_percent_for_both': bool(rms > .02),
            'peak_at_least_one_error_lower_bound': peak/2,
            'peak_incompatible_with_one_percent_for_both': bool(peak > .02),
            'interpretation': 'For any identical local prediction P, max(||A-P||,||B-P||) >= ||A-B||/2 on the same fixed scale.'},
    }


def compare_pair(a, b, amplitude, incident_n):
    """Compare all six complex fields without aligning phase or renormalizing."""
    xa, xb = _validate_fields(a), _validate_fields(b)
    if not np.array_equal(xa, xb):
        raise ValueError('Central comparison grid differs')
    if not all(math.isfinite(v) and v > 0 for v in (amplitude, incident_n)):
        raise ValueError('Fixed incident amplitude and index must be finite and positive')
    h0 = amplitude*incident_n/Z0
    result = {'E': _metrics(np.asarray(a['E']), np.asarray(b['E']), amplitude),
              'H': _metrics(np.asarray(a['H']), np.asarray(b['H']), h0)}
    joint_a = np.concatenate([np.asarray(a['E'])/amplitude, np.asarray(a['H'])/h0])
    joint_b = np.concatenate([np.asarray(b['E'])/amplitude, np.asarray(b['H'])/h0])
    result['joint_dimensionless_six_fields'] = _metrics(joint_a, joint_b, 1.)
    return result


def slicing_self_check(fields, cfg):
    """Check extraction/slicing bookkeeping only; this is no FEM accuracy gate."""
    width = cfg['si']['cell_width_m']
    actual = central_cell(fields, width)
    n = cfg['comsol']['samples_per_cell']
    expected = (np.arange(n)+.5)*width/n-width/2
    matches = np.array_equal(actual['offset_m'], expected)
    identity = all(np.array_equal(actual[k], fields[k]) for k in ('E', 'H'))
    scan = {'offset_m': fields['scan_x_m'], 'E': fields['scan_E'], 'H': fields['scan_H']}
    sliced_scan = central_cell(scan, width)
    indices = [i for i, x in enumerate(scan['offset_m']) if -width/2 <= x < width/2]
    scan_matches = (np.array_equal(sliced_scan['offset_m'], np.asarray(scan['offset_m'])[indices]) and
                    all(np.array_equal(sliced_scan[k], np.asarray(scan[k])[:, indices]) for k in ('E', 'H')))
    return {'passed': bool(matches and identity and scan_matches),
            'central_sample_count': len(actual['offset_m']), 'full_scan_central_sample_count': len(indices),
            'central_offsets_equal_export_contract': bool(matches),
            'central_export_slice_is_identity': bool(identity), 'full_scan_slice_matches_physical_indices': bool(scan_matches),
            'scope': 'Pure slicing/grid self-check; no independent re-interpolation, solve or numerical-convergence evidence'}
