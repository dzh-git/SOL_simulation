"""Sequential real-COMSOL experiments; unavailable data always stops or queues.

This module never creates solver fields. Analytic interface fields are used only
as labelled references, and Python propagated fields are labelled predictions.
"""
from copy import deepcopy
from pathlib import Path
import json
import math
import numpy as np
from ..configuration import (normalized, signature, response_signature,
                             geometry_signature, validation_signature, write_json)
from ..comsol_backend.worker import run_task
from ..comsol_backend.background import interface_fields, native_to_cylindrical
from ..geometry.coding import cell_count, windows


def workflow_snapshot(cfg, directory, resume=False):
    """An existing run is readable only with explicit resume and identical config."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'config_snapshot.json'
    cfg = normalized(cfg)
    if path.exists():
        if not resume:
            raise FileExistsError('Existing workflow snapshot requires --run-dir explicit resume')
        if signature(json.loads(path.read_text(encoding='utf8'))) != signature(cfg):
            raise ValueError('Configuration snapshot mismatch; create a new run')
    else:
        write_json(path, cfg)
    return cfg


def enumerate_codes(cfg):
    """Bound the combinatorial count and storage before allocating the list."""
    width = 2*cfg['database']['half_width']+1
    maximum = cfg['database']['max_codes']
    if maximum < 1 or width > int(maximum).bit_length() or (1 << width) > maximum:
        raise ValueError(f'Response enumeration 2^{width} exceeds database.max_codes={maximum}')
    count = 1 << width
    # Includes both polarisations, complex E/H, HDF overhead; MPH files are
    # explicitly excluded because their resource use is measured by the worker.
    estimate = count*(12*cfg['comsol']['samples_per_cell']*16+16384)
    if estimate > cfg['resources']['max_database_gb']*1e9:
        raise ValueError('Response enumeration exceeds database storage budget')
    return [format(value, f'0{width}b') for value in range(count)]


def _load_fields(directory, polarization, dimension=2):
    directory = Path(directory)
    path = directory/f'fields_{polarization}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'Missing COMSOL fields export: {path}')
    model = directory/f'solved_{polarization}.mph'
    if not model.is_file():
        raise FileNotFoundError(f'Missing original solved state: {model}')
    with np.load(path, allow_pickle=False) as archive:
        required = ['E', 'H']+(['offset_m'] if dimension == 2 else ['x_m', 'y_m'])
        if any(key not in archive for key in required):
            raise ValueError(f'Incomplete fields export: {path}')
        result = {key: np.asarray(archive[key]) for key in archive.files if key != 'metadata_json'}
        if 'metadata_json' not in archive:
            raise ValueError(f'Missing export provenance: {path}')
        metadata = json.loads(str(archive['metadata_json']))
    if metadata.get('source') != 'COMSOL' or metadata.get('dimension') != dimension:
        raise ValueError(f'Wrong fields provenance/dimension: {path}')
    from ..response_database.provenance import resolve_exported_model
    if resolve_exported_model(path,metadata).resolve() != model.resolve():
        raise ValueError(f'Export solved-state provenance mismatch: {path}')
    for key in ('E', 'H'):
        if not np.iscomplexobj(result[key]) or not np.all(np.isfinite(result[key])):
            raise ValueError(f'Nonfinite/noncomplex COMSOL {key}: {path}')
        expected = (3,len(result['offset_m'])) if dimension == 2 else (3,len(result['y_m']),len(result['x_m']))
        if result[key].shape != expected:
            raise ValueError(f'Wrong COMSOL {key} sampling shape: {path}')
    result['source_model'] = str(model.resolve())
    return result


def _put_response(cfg, store, code, directory, record):
    if store.origin != 'COMSOL' or store.signature != response_signature(cfg):
        raise ValueError('Response database origin/signature mismatch')
    if record.get('source') != 'COMSOL' or not all(pol in record.get('power_audits', {}) for pol in ('TE', 'TM')):
        raise ValueError('COMSOL response export lacks original power audits')
    for pol,audit in record['power_audits'].items():
        if not audit_acceptance(audit,cfg['locality']['numerical_tolerance'])['passed']:
            raise ValueError(f'COMSOL response power audit failed for {code}/{pol}')
    data, models = {}, []
    for pol in ('TE', 'TM'):
        fields = _load_fields(directory, pol)
        if 'offset_m' in data and not np.array_equal(data['offset_m'], fields['offset_m']):
            raise ValueError('TE/TM export sampling differs')
        data.update({f'E_{pol}': fields['E'], f'H_{pol}': fields['H'], 'offset_m': fields['offset_m']})
        for key in ('upper_E', 'upper_H'):
            if key in fields:
                data[f'{key}_{pol}'] = fields[key]
        models.append(fields['source_model'])
    return store.put(code, data, {'source': 'COMSOL', 'source_models': models,
                                'power_audits': record['power_audits'],
                                'task': str((Path(directory)/'task.json').resolve())})


def build_responses(cfg, store, codes, jobs_dir, resume=False, task_runner=None):
    """One real planar TE/TM job per missing code, preserving every MPH file."""
    runner = task_runner or run_task
    for code in store.missing(codes):
        directory = Path(jobs_dir)/('code_'+code)
        if task_runner is None:
            record = runner(cfg, directory, kind='planar', pattern=code, resume=resume)
            directory = Path(record.get('artifact_directory', directory))
        else:
            record, directory = runner(cfg, 'planar', code, 'response_'+code)
        _put_response(cfg, store, code, directory, record)
    return {'status': 'complete', 'codes': list(store.codes), 'version': store.version}


def relative_error(actual, reference):
    actual, reference = np.asarray(actual), np.asarray(reference)
    if actual.shape != reference.shape:
        raise ValueError('Field comparison grid/shape mismatch')
    denominator = np.linalg.norm(reference)
    if not denominator:
        return float(np.linalg.norm(actual))
    return float(np.linalg.norm(actual-reference)/denominator)


def audit_acceptance(audit, tolerance):
    """Absolute conservation and paired periodic side flux are necessary gates."""
    try:
        pin = float(audit['incident_power'])
        sides = np.asarray(audit['side_outward'], float)
        values = [pin, audit['transmission'], audit['reflection'], audit['absorption'],
                  audit['closed_box_residual'], audit['balance_relative'], *sides]
        if pin <= 0 or len(sides) not in (2, 4) or not np.all(np.isfinite(values)):
            raise ValueError('Nonfinite or incomplete power audit')
        balance = max(abs(audit['closed_box_residual'])/pin, abs(audit['balance_relative']))
        pair_error = float(np.max(np.abs(sides.reshape(-1, 2).sum(axis=1)))/pin)
        r, t, a = audit['reflection'], audit['transmission'], audit['absorption']/pin
        physical = r >= -tolerance and t >= -tolerance and a >= -tolerance and r <= 1+tolerance and t <= 1+tolerance
        incoming=audit.get('incident_source_check')
        source_passed=bool(incoming['passed']) if incoming is not None else True
        passed = bool(physical and balance <= tolerance and pair_error <= tolerance and source_passed)
        return {'passed': passed, 'balance_relative': balance,
                'periodic_side_pair_relative': pair_error, 'passive_power_range': bool(physical),
                'incident_source_measured':incoming is not None,'incident_source_passed':source_passed if incoming is not None else None}
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        return {'passed': False, 'balance_relative': None, 'error': str(error)}


def regional_field_errors(predicted, reference, x_m, y_m, period_m, band_m):
    """Report fixed seam/corner errors separately from the whole-cell norm."""
    xx, yy = np.meshgrid(x_m, y_m, indexing='xy')
    dx, dy = period_m/2-np.abs(xx), period_m/2-np.abs(yy)
    masks = {'global': np.ones(xx.shape, bool), 'seam': (dx <= band_m) | (dy <= band_m),
             'corner': (dx <= band_m) & (dy <= band_m)}
    if any(not np.any(mask) for mask in masks.values()):
        raise ValueError('Reference grid cannot resolve seam/corner regions')
    return {name: relative_error(np.asarray(predicted)[:, mask], np.asarray(reference)[:, mask])
            for name, mask in masks.items()}


def _background_check(cfg, directory, record):
    """Compare complex E/H and power with a separately labelled Fresnel reference."""
    depth = cfg['comsol']['extraction_depth_nm']*1e-9
    p = cfg['physics']
    na, ng = p['incident_n'], complex(p['substrate_n'], -p['substrate_kappa'])
    reflection = abs((na-ng)/(na+ng))**2
    errors, findings = {}, []
    for pol in ('TE', 'TM'):
        fields = _load_fields(directory, pol)
        ref_e, ref_h = interface_fields(np.full_like(fields['offset_m'], -depth), cfg, pol)
        ref_e, ref_h = native_to_cylindrical(ref_e), native_to_cylindrical(ref_h)
        audit = record['power_audits'][pol]
        bottom_depth = -audit['bottom_z_m']
        transmission = ng.real/na*abs(2*na/(na+ng))**2*math.exp(-4*math.pi*p['substrate_kappa']*bottom_depth/(p['wavelength_nm']*1e-9))
        errors[pol] = {'complex_E': relative_error(fields['E'], ref_e),
                       'complex_H': relative_error(fields['H'], ref_h),
                       'R_absolute': abs(audit['reflection']-reflection),
                       'T_absolute': abs(audit['transmission']-transmission),
                       'side_relative': abs(audit['side_net'])/audit['incident_power'],
                       'balance_relative': audit['balance_relative'],
                       'analytic_R': reflection, 'analytic_T_at_audit_bottom': transmission,
                       'power_audit': audit}
        if all(key in fields for key in ('scan_E','scan_H','scan_x_m')):
            se,sh=interface_fields(np.full_like(fields['scan_x_m'],-depth),cfg,pol)
            errors[pol]['scan_complex_E']=relative_error(fields['scan_E'],native_to_cylindrical(se))
            errors[pol]['scan_complex_H']=relative_error(fields['scan_H'],native_to_cylindrical(sh))
    worst = max(value for row in errors.values() for key, value in row.items()
                if key not in ('analytic_R', 'analytic_T_at_audit_bottom', 'power_audit'))
    passed = worst <= cfg['locality']['numerical_tolerance']
    if not passed:
        findings.append(f'Planar zero-pattern background failed: worst complex-field/power error={worst:.6g}')
    return {'passed': passed, 'worst_error': worst, 'polarizations': errors,
            'reference_source': 'analytic Fresnel, never COMSOL data', 'findings': findings}


def make_gate(cfg, checks, findings, status='completed', results=None):
    full = bool(cfg['locality']['full_sweep'])
    stages=('background','numerical','locality','reconstruction')
    results=results or {}
    evidence_complete=all(results.get(key,{}).get('passed',False) for key in stages)
    return {'schema': 1, 'source': 'COMSOL', 'passed': bool(full and evidence_complete and all(checks.get(k, False) for k in stages)), 'status': status,
            'checks': checks, 'response_signature': response_signature(cfg),
            'geometry_signature': geometry_signature(cfg), 'findings': list(findings),
            'validation_signature': validation_signature(cfg),
            'tested_scope': {'full_sweep': full, 'production_period_um': cfg['geometry']['period_um'],
                             'validation_period_um': cfg['locality']['validation_period_um'],
                             'half_widths': cfg['locality']['half_widths'],
                             'reference_cells': cfg['locality']['reference_cells'],
                             'interpretation': '小周期全波和有限样本不构成160um器件全波证明；无有效焦点扫描。'},
            'results': results, 'evidence_complete':evidence_complete,'valid_focus': None, 'fwhm_m': None}


def periodic_resample(value, ny, nx):
    """Fourier resample complex periodic fields, preserving cell-center phase."""
    from scipy.signal import resample
    from scipy.ndimage import fourier_shift
    value=np.asarray(value)
    if value.ndim != 3 or value.shape[0] != 3:
        raise ValueError('Periodic vector field must have shape (3, Ny, Nx)')
    shift=[-(.5-.5*ny/value.shape[1]),-(.5-.5*nx/value.shape[2])]
    result=[]
    for component in value:
        sampled=resample(resample(component,ny,axis=0),nx,axis=1)
        result.append(np.fft.ifftn(fourier_shift(np.fft.fftn(sampled),shift)))
    return np.asarray(result)


class _Jobs:
    def __init__(self, out, resume, full):
        self.out, self.resume, self.limit = Path(out), resume, None if full else 20
        self.jobs = {}
        self.started_keys = set()

    def __call__(self, cfg, kind, pattern, label):
        key = signature({'config': normalized(cfg), 'kind': kind, 'pattern': pattern})
        if key in self.jobs:
            return self.jobs[key]
        if self.limit is not None and len(self.started_keys) >= self.limit:
            raise RuntimeError(f'Local validation model budget={self.limit} exhausted; no implicit expansion')
        directory = self.out/(label+'_'+key[:10])
        self.started_keys.add(key)
        record = run_task(cfg, directory, kind=kind, pattern=pattern, resume=self.resume)
        if record.get('source') == 'COMSOL':
            for pol, audit in record.get('power_audits', {}).items():
                accepted = audit_acceptance(audit, cfg['locality']['numerical_tolerance'])
                if not accepted['passed']:
                    raise ValueError(f'Absolute COMSOL power audit failed for {label}/{pol}: {accepted}')
        directory = Path(record.get('artifact_directory', directory))
        self.jobs[key] = record, directory
        return record, directory


def _central_comparison(short_dir, reference_dir):
    rows = {}
    for pol in ('TE', 'TM'):
        short, reference = _load_fields(short_dir, pol), _load_fields(reference_dir, pol)
        if not np.array_equal(short['offset_m'], reference['offset_m']):
            raise ValueError('Central response grids differ')
        rows[pol] = {key: relative_error(short[key], reference[key]) for key in ('E', 'H')}
    return rows, max(value for row in rows.values() for value in row.values())


def patterned_numerical_check(cfg,jobs):
    """Measure the discretization floor of nonuniform coupled strips."""
    patterns=['010','101']
    if cfg['locality']['full_sweep']:
        patterns.extend(['0011001','1110111','1000001'])
    cases=[]
    nominal=[]
    for pattern in patterns:
        record,directory=jobs(cfg,'planar',pattern,'numerical_'+pattern)
        nominal.append((pattern,record,directory))
        variants=[]
        for name in ('mesh_refined','pml_thicker'):
            variant=deepcopy(cfg);variant.pop('si',None)
            if name=='mesh_refined':
                variant['comsol']['mesh_scale']*=.7
            else:
                variant['comsol']['pml_nm']*=1.5
                variant['comsol']['pml_layers']+=4
            other,path=jobs(variant,'planar',pattern,'numerical_'+pattern+'_'+name)
            fields,error=_central_comparison(path,directory)
            power_errors={}
            for pol,audit in record.get('power_audits',{}).items():
                changed=other['power_audits'][pol]
                power_errors[pol]={key:abs(changed[key]-audit[key]) for key in ('reflection','transmission','balance_relative')}
            worst=max([error]+[v for row in power_errors.values() for v in row.values()])
            variants.append({'name':name,'complex_field_change':fields,'power_change':power_errors,
                             'worst_change':worst,'passed':worst<=cfg['locality']['numerical_tolerance'],
                             'directory':str(path)})
        cases.append({'pattern':pattern,'variants':variants,'directory':str(directory),
                      'passed':all(row['passed'] for row in variants)})
    return {'passed':all(row['passed'] for row in cases),'cases':cases,
            'worst_error':max(row['worst_change'] for case in cases for row in case['variants']),
            '_nominal_responses':nominal}


def reference_patterns(cfg,count):
    """Explicit full-sweep topologies; deterministic, no assumed complements."""
    loc=cfg['locality']
    seeds=loc['random_seeds'] if loc['full_sweep'] else loc['random_seeds'][:1]
    patterns=[('random_'+str(seed),''.join(np.random.default_rng(seed).choice(['0','1'],count))) for seed in seeds]
    patterns.append(('ones','1'*count))
    if loc['full_sweep']:
        from ..initialization.fresnel import fresnel_pattern
        dr=cfg['geometry']['cell_width_nm']*1e-9
        seed=fresnel_pattern(count*dr*np.sqrt(2),dr,cfg['physics']['wavelength_nm']*1e-9,
                             complex(cfg['physics']['substrate_n'],-cfg['physics']['substrate_kappa']),
                             cfg['target']['focal_depth_um']*1e-6,phase_offset=np.pi/2)
        seed=(seed+'0'*count)[:count]
        center=count//2
        patterns.extend([('zeros','0'*count),('alternating',''.join(str(i%2) for i in range(count))),
                         ('0011',('0011'*((count+3)//4))[:count]),('fresnel',seed),
                         ('wide_block',''.join('1' if abs(i-center)<max(2,count//4) else '0' for i in range(count))),
                         ('narrow_gap','1'*center+'0'+'1'*(count-center-1))])
    return patterns


def remote_completions(pattern,half_width,seed,full=False):
    center=len(pattern)//2
    rng=np.random.default_rng(seed+104729)
    options={'inverse':''.join(str(1-int(bit)) for bit in pattern)}
    if full:
        options={'zeros':'0'*len(pattern),'ones':'1'*len(pattern),
                 'periodic':('0011'*((len(pattern)+3)//4))[:len(pattern)],
                 'random':''.join(rng.choice(['0','1'],len(pattern)))}
    return {name:''.join(old if abs(i-center)<=half_width else new
                         for i,(old,new) in enumerate(zip(pattern,completion)))
            for name,completion in options.items()}


def _locality(cfg, jobs):
    loc = cfg['locality']
    count = loc['reference_cells']
    if count % 2 == 0:
        count += 1
    center = count//2
    patterns=reference_patterns(cfg,count)
    curves = []
    references = []
    for name, pattern in patterns:
        _, reference = jobs(cfg, 'planar', pattern, 'P1_reference_'+name)
        references.append({'name': name, 'pattern': pattern, 'directory': str(reference.resolve())})
        for half in loc['half_widths']:
            code = pattern[center-half:center+half+1]
            _, short = jobs(cfg, 'planar', code, f'P1_K{half}_{name}')
            polarizations, error = _central_comparison(short, reference)
            curves.append({'background': name, 'half_width': half, 'error': error,
                           'polarizations': polarizations, 'reference': str(reference), 'local': str(short)})
        if loc['full_sweep']:
            # A changed central bit is an independent response; never infer it
            # from the original code or assume complement symmetry.
            flipped = pattern[:center]+str(1-int(pattern[center]))+pattern[center+1:]
            _, changed = jobs(cfg, 'planar', flipped, 'P1_central_flip_'+name)
            for half in loc['half_widths']:
                _, short = jobs(cfg, 'planar', flipped[center-half:center+half+1], f'P1_flip_K{half}_{name}')
                polarizations, error = _central_comparison(short, changed)
                curves.append({'background': name+'_central_flip', 'half_width': half,
                               'error': error, 'polarizations': polarizations})
    # DB K is the acceptance window: a larger experimental K cannot authorize
    # an inadequately tested smaller database window.
    first = patterns[0][1]
    half = cfg['database']['half_width']
    completions=remote_completions(first,half,loc['random_seeds'][0],loc['full_sweep'])
    if all(remote==first for remote in completions.values()):
        return {'passed': False, 'curves': curves, 'references': references,
                'worst_error': max(row['error'] for row in curves),
                'findings': ['Reference window has no remote cells; remote-completion test unavailable']}
    remote_rows=[]
    for name,remote in completions.items():
        _,far=jobs(cfg,'planar',remote,'P1_remote_'+name)
        polarizations,error=_central_comparison(far,Path(references[0]['directory']))
        remote_rows.append({'completion':name,'error':error,'polarizations':polarizations,
                            'directory':str(far),'fixed_half_width':half})
    remote_error=max(row['error'] for row in remote_rows)
    expanded = deepcopy(cfg)
    expanded.pop('si', None)
    expanded['comsol']['supercell_cells'] = 2*cfg['comsol']['supercell_cells']
    _, larger = jobs(expanded, 'planar', first, 'P1_supercell_doubled')
    supercell_polarizations, supercell_error = _central_comparison(larger, Path(references[0]['directory']))
    # The selected database K must pass, not just a larger experimental K.
    selected = [row['error'] for row in curves if row['half_width'] == cfg['database']['half_width']]
    worst = max(selected+[remote_error,supercell_error]) if selected else None
    passed = worst is not None and worst <= loc['field_tolerance']
    return {'passed': passed, 'curves': curves, 'references': references,
            'remote_completion': {'error':remote_error,'fixed_half_width':half,'cases':remote_rows},
            'supercell_sensitivity': {'error':supercell_error,'polarizations':supercell_polarizations,
                                     'base_cells':cfg['comsol']['supercell_cells'],
                                     'expanded_cells':expanded['comsol']['supercell_cells'],
                                     'directory':str(larger)},
            'worst_error': worst, 'all_tested_worst_error': max(row['error'] for row in curves),
            'coverage': {'background_count': len(patterns), 'central_flips': loc['full_sweep'],
                         'remote_completions':len(remote_rows),'remote_completion_names':list(completions),
                         'coverage_complete':loc['full_sweep'],
                         'selected_database_half_width': cfg['database']['half_width']},
            'findings': [] if passed else ['P1 locality or remote-completion error exceeds unchanged tolerance']}


def _validation_configuration(cfg):
    local = deepcopy(cfg)
    local.pop('si', None)
    period = cfg['locality']['validation_period_um']
    local['geometry'].update(period_um=period, binary_pattern=None)
    # Keep both disks fully inside the physical unit cell and the ROI.
    maximum = min(period*1000*.8, cfg['propagation']['target_half_width_nm']*1.8)
    if local['target']['disk_diameters_nm'][-1] > maximum:
        local['target']['disk_diameters_nm'] = [maximum/2, maximum]
    return normalized(local)


def efficiency_errors(reference,prediction,relative_tolerance=.05,near_zero=1e-8,absolute_tolerance=1e-8):
    """Do not let low efficiency hide a large fractional prediction error."""
    absolute=[abs(a-b) for a,b in zip(reference,prediction)]
    relative=[error/abs(a) if abs(a)>near_zero else None for a,error in zip(reference,absolute)]
    conditions=[error<=absolute_tolerance if rel is None else rel<=relative_tolerance for error,rel in zip(absolute,relative)]
    return {'passed':all(conditions),'absolute_errors':absolute,'relative_errors':relative,
            'relative_tolerance':relative_tolerance,'near_zero_reference_threshold':near_zero,
            'near_zero_absolute_tolerance':absolute_tolerance,'disk_passed':conditions}


def _uniform_height_check(fields,cfg,height):
    from ..comsol_backend.background import Z0
    p=cfg['physics'];na=p['incident_n']
    ng=complex(p['substrate_n'],-p['substrate_kappa'])
    nr=complex(p['ring_n'],-p['ring_kappa'])
    k=2*np.pi/(p['wavelength_nm']*1e-9)
    r01=(na-nr)/(na+nr);r12=(nr-ng)/(nr+ng)
    amplitude=p['amplitude_V_per_m']*(2*na/(na+nr))*(2*nr/(nr+ng))*np.exp(1j*k*(na-nr)*height)/(1+r01*r12*np.exp(-2j*k*nr*height))
    amplitude*=np.exp(-1j*k*ng*cfg['comsol']['extraction_depth_nm']*1e-9)
    e=np.zeros_like(fields['E']);h=np.zeros_like(fields['H'])
    e[0]=amplitude;h[1]=-ng/Z0*amplitude
    errors={'complex_E':relative_error(fields['E'],e),'complex_H':relative_error(fields['H'],h),
            'x_component_phase_error_rad':float(np.angle(np.mean(fields['E'][0])/amplitude))}
    return {'reference':'analytic planar air/relief/substrate transfer, including height phase',
            'height_m':height,'errors':errors,
            'tolerance':cfg['locality']['numerical_tolerance'],
            'passed':max(abs(v) for v in errors.values())<=cfg['locality']['numerical_tolerance']}


def propagation_plane_check(actual, period_m, wavelength_m, substrate_index, tolerance):
    """Compare outgoing propagation to a second independently extracted FEM plane."""
    from ..propagation.periodic import PeriodicPropagator
    required = ('E_fine', 'H_fine', 'check_E', 'check_H', 'check_distance_m')
    if not all(key in actual for key in required):
        return {'passed': False, 'status': 'unavailable',
                'reason': 'Independent real FEM comparison plane was not exported'}
    distance = float(actual['check_distance_m'])
    operator = PeriodicPropagator(actual['E_fine'], actual['H_fine'],
                                  period_m, wavelength_m, substrate_index)
    e, h = operator.fields(distance)
    error_e = relative_error(e, actual['check_E'])
    error_h = relative_error(h, actual['check_H'])
    return {'passed': max(error_e, error_h) <= tolerance, 'status': 'measured',
            'complex_E_relative': error_e, 'complex_H_relative': error_h,
            'distance_m': distance, 'tolerance': tolerance,
            'reference': 'Independent FEM interpolation at the second plane; same solved model',
            'diagnostics': operator.diagnostics}


def propagation_sampling_check(actual, cfg, target_axis, pin):
    """Independent source sampling and target integration refinement checks."""
    from ..propagation.periodic import PeriodicPropagator
    from ..objectives.power import disk_powers
    if not all(key in actual for key in ('E', 'H', 'E_fine', 'H_fine')):
        return {'passed': False, 'status': 'unavailable', 'reason': 'Refined real-source export missing'}
    period, lam = cfg['geometry']['period_um']*1e-6, cfg['physics']['wavelength_nm']*1e-9
    index = complex(cfg['physics']['substrate_n'], -cfg['physics']['substrate_kappa'])
    depth = cfg['target']['focal_depth_um']*1e-6-cfg['comsol']['extraction_depth_nm']*1e-9
    coarse = PeriodicPropagator(actual['E'], actual['H'], period, lam, index)
    fine = PeriodicPropagator(actual['E_fine'], actual['H_fine'], period, lam, index)
    ce, ch = coarse.fields(depth, target_axis, target_axis)
    fe, fh = fine.fields(depth, target_axis, target_axis)
    error_e, error_h = relative_error(ce, fe), relative_error(ch, fh)
    spacing = target_axis[1]-target_axis[0]
    left, extent = target_axis[0]-spacing/2, spacing*len(target_axis)
    fine_axis = left+(np.arange(2*len(target_axis))+.5)*extent/(2*len(target_axis))
    qe, qh = fine.fields(depth, fine_axis, fine_axis)
    radii = [d*.5e-9 for d in cfg['target']['disk_diameters_nm']]
    base_power = disk_powers(fe, fh, target_axis, target_axis, radii, pin)
    fine_power = disk_powers(qe, qh, fine_axis, fine_axis, radii, pin)
    power_check = efficiency_errors(fine_power['eta'], base_power['eta'], relative_tolerance=.005)
    return {'passed': error_e <= .005 and error_h <= .005 and power_check['passed'],
            'status': 'measured', 'source_field_E_relative': error_e,
            'source_field_H_relative': error_h, 'power_quadrature': power_check,
            'refined_disk_metrics': fine_power, 'source_sampling_ratio': 2, 'target_sampling_ratio': 2}


def _reconstruction(cfg, out, store, jobs):
    from ..nearfield.forward import LocalForwardModel
    from ..propagation.periodic import PeriodicPropagator
    from ..objectives.power import disk_powers, periodic_plane_power
    local = _validation_configuration(cfg)
    count = cell_count(local['si']['period_m'], local['si']['cell_width_m'])
    patterned = ''.join('1' if i%3 == 1 else '0' for i in range(count))
    patterns = ['0'*count, '1'*count, patterned]
    codes = sorted({code for pattern in patterns for code in windows(pattern, cfg['database']['half_width'])})
    if not cfg['locality']['full_sweep']:
        # Local all explicitly builds the bounded 8-code research library.
        codes = enumerate_codes(cfg)
    build_responses(cfg, store, codes, Path(out)/'jobs', task_runner=jobs)
    frozen_version = store.version
    results = []
    for pattern in patterns:
        record, directory = jobs(local, 'periodic3d', pattern, 'reconstruction_'+pattern)
        actual = _load_fields(directory, 'TM', 3)
        model = LocalForwardModel(local, store, Path(out)/'contributions', research=True)
        # Export spacing is set from period/source_step, including odd grids.
        # Reconstruction uses its own even FFT grid; resample periodic Fourier
        # fields, never linear-wrap the edge values or compare shifted pixels.
        e, h = model.reconstruct(pattern)
        ny,nx=actual['E'].shape[1:]
        pe, ph = periodic_resample(e,ny,nx), periodic_resample(h,ny,nx)
        source_errors = {'E': relative_error(pe, actual['E']), 'H': relative_error(ph, actual['H'])}
        band = min(max(local['si']['cell_width_m'], local['si']['wavelength_m']/local['physics']['substrate_n']),
                   model.period*.2)
        regional = {'E': regional_field_errors(pe, actual['E'], actual['x_m'], actual['y_m'], model.period, band),
                    'H': regional_field_errors(ph, actual['H'], actual['x_m'], actual['y_m'], model.period, band)}
        index = complex(local['physics']['substrate_n'], -local['physics']['substrate_kappa'])
        operator = PeriodicPropagator(actual['E'], actual['H'], model.period, model.wavelength, index)
        ae, ah = operator.fields(model.depth, model.target_axis, model.target_axis)
        te, th, diagnostics = model.full_fields(pattern)
        target_errors = {'E': relative_error(te, ae), 'H': relative_error(th, ah)}
        radii = local['si']['disk_radii_m']
        actual_metrics = disk_powers(ae, ah, model.target_axis, model.target_axis, radii, model.pin)
        predicted_metrics = disk_powers(te, th, model.target_axis, model.target_axis, radii, model.pin)
        eta_error = max(abs(a-b) for a,b in zip(actual_metrics['eta'], predicted_metrics['eta']))
        efficiency=efficiency_errors(actual_metrics['eta'],predicted_metrics['eta'])
        uniform=(_uniform_height_check(actual,local,local['geometry']['ring_height_nm']*1e-9 if set(pattern)=={'1'} else 0.)
                 if len(set(pattern))==1 else None)
        sampling = propagation_sampling_check(actual, local, model.target_axis, model.pin)
        plane_check = propagation_plane_check(actual, model.period, model.wavelength, index,
                                              cfg['locality']['numerical_tolerance'])
        numerical3d = {'status': 'not_measured_in_limited_scope', 'passed': False}
        if cfg['locality']['full_sweep']:
            variants = []
            for control in ('mesh', 'pml'):
                variant = deepcopy(local)
                variant.pop('si', None)
                if control == 'mesh':
                    variant['comsol']['mesh_scale'] *= .7
                else:
                    variant['comsol']['pml_nm'] *= 1.5
                    variant['comsol']['pml_layers'] += 4
                _, reference_dir = jobs(variant, 'periodic3d', pattern, 'threeD_'+control+'_'+pattern)
                reference = _load_fields(reference_dir, 'TM', 3)
                errors = {field: relative_error(actual[field], reference[field]) for field in ('E', 'H')}
                variants.append({'control': control, 'errors': errors,
                                 'passed': max(errors.values()) <= cfg['locality']['numerical_tolerance']})
            numerical3d = {'status': 'measured', 'variants': variants,
                           'passed': all(row['passed'] for row in variants)}
        path = Path(out)/('comparison_'+pattern+'.npz')
        np.savez_compressed(path, x_m=actual['x_m'], y_m=actual['y_m'],
                            comsol_source_E=actual['E'], comsol_source_H=actual['H'],
                            python_source_E=pe, python_source_H=ph, target_axis_m=model.target_axis,
                            propagated_comsol_E=ae, propagated_comsol_H=ah,
                            python_target_E=te, python_target_H=th)
        audits = {pol: audit_acceptance(audit, cfg['locality']['numerical_tolerance'])
                  for pol, audit in record['power_audits'].items()}
        results.append({'pattern': pattern, 'source_errors': source_errors, 'target_errors': target_errors,
                        'regional_errors': regional, 'seam_corner_band_m': band, 'audit_acceptance': audits,
                        'sampling_check': sampling, 'propagation_plane_check': plane_check, 'numerical3d': numerical3d,
                        'eta_absolute_error': eta_error,'efficiency_errors':efficiency,'uniform_height_check':uniform,
                        'actual_source_plane_power_W': periodic_plane_power(actual['E'],actual['H'],model.period),
                        'propagated_comsol_metrics': actual_metrics, 'python_prediction_metrics': predicted_metrics,
                        'power_audits': record['power_audits'], 'original_comsol_model': actual['source_model'],
                        'comparison_file': str(path.resolve()), 'diagnostics': diagnostics,
                        'target_reference': 'Python angular-spectrum propagation of actual COMSOL near fields; not a COMSOL focal-plane solve'})
    if store.version != frozen_version:
        raise ValueError('Response version changed during reconstruction validation')
    worst = max([value for row in results for errors in (row['source_errors'], row['target_errors'])
                 for value in errors.values()]+[value for row in results for component in row['regional_errors'].values()
                                               for value in component.values()])
    passed=worst<=cfg['locality']['reconstruction_tolerance'] and all(row['efficiency_errors']['passed'] and
            (row['uniform_height_check'] is None or row['uniform_height_check']['passed']) and
            row['sampling_check']['passed'] and row['propagation_plane_check']['passed'] and
            (not cfg['locality']['full_sweep'] or row['numerical3d']['passed']) and
            all(audit['passed'] for audit in row['audit_acceptance'].values()) for row in results)
    return {'passed':passed, 'worst_error': worst,
            'cases': results, 'configuration': local, 'response_version': frozen_version,
            'findings': [] if passed else ['Real3D field/5% efficiency/height-phase comparison failed unchanged tolerance']}


def run_validation(cfg, out, store, resume=False):
    """Run coarse hard gates before expensive jobs; always persist failed findings."""
    out = Path(out)
    cfg = workflow_snapshot(cfg, out, resume)
    checks = {key: False for key in ('background','numerical','locality','reconstruction')}
    findings, results = [], {}
    jobs = _Jobs(out/'jobs', resume, cfg['locality']['full_sweep'])
    status = 'started'
    def save():
        gate = make_gate(cfg, checks, findings, status, results)
        gate['tested_scope']['actual_unique_models'] = len(jobs.started_keys)
        gate['tested_scope']['database_codes_count'] = len(store.codes)
        gate['response_version'] = store.version
        gate['response_manifest'] = store.manifest()
        write_json(out/'validation_gate.json', gate)
        return gate
    try:
        zero = '0'*(2*cfg['database']['half_width']+1)
        # The background checker is a dedicated seam for non-solver unit tests.
        # With a real runner, the job always supplies the original files.
        record, directory = jobs(cfg, 'planar', zero, 'background')
        results['background'] = _background_check(cfg, directory, record)
        results['background']['directory'] = str(directory.resolve())
        checks['background'] = results['background']['passed']
        findings.extend(results['background'].get('findings', []))
        if not checks['background']:
            status = 'stopped_background'
            return save()
        _put_response(cfg, store, zero, directory, record)
        results['numerical']=patterned_numerical_check(cfg,jobs)
        nominal=results['numerical'].pop('_nominal_responses')
        checks['numerical']=results['numerical']['passed']
        if not checks['numerical']:
            findings.append('Mesh/PML numerical floor failed; expensive stages skipped')
            status = 'stopped_numerical'
            return save()
        for code,record,directory in nominal:
            if len(code)==len(zero):
                _put_response(cfg,store,code,directory,record)
        results['locality'] = _locality(cfg,jobs)
        checks['locality'] = results['locality']['passed']
        findings.extend(results['locality']['findings'])
        if not checks['locality'] and cfg['locality']['full_sweep']:
            status = 'stopped_locality'
            return save()
        results['reconstruction'] = _reconstruction(cfg,out,store,jobs)
        checks['reconstruction'] = results['reconstruction']['passed']
        findings.extend(results['reconstruction']['findings'])
        status = 'completed' if all(checks.values()) else 'completed_with_failed_checks'
        if not cfg['locality']['full_sweep']:
            findings.append('本机有限研究验证，production gate 保持 false，不进行生产优化。')
        return save()
    except Exception as error:
        findings.append(f'{type(error).__name__}: {error}')
        status = 'failed'
        return save()
