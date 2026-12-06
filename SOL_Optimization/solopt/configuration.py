"""Explicit physical configuration, SI conversion, and independent cache signatures."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math


def default_config():
    """Schema template. The substrate must be explicitly confirmed before use."""
    return {
        'schema_version': 1, 'label': 'periodic_gan405',
        'physics': {'wavelength_nm': 405., 'incident_n': 1.,
                    'substrate_n': 2.544217266837, 'substrate_kappa': 0.,
                    'ring_n': 2.544217266837, 'ring_kappa': 0.,
                    'substrate_model': 'pending', 'substrate_thickness_um': None,
                    'direction': '-z', 'polarization': 'x', 'amplitude_V_per_m': 1.},
        'geometry': {'period_um': 160., 'cell_width_nm': 100.,
                     'ring_height_nm': 150., 'binary_pattern': None},
        'target': {'focal_depth_um': 350., 'disk_diameters_nm': [500., 1000.],
                   'objective': 'eta_500', 'weights': [1., 0.]},
        'comsol': {'version': '6.4', 'cores': 2, 'field_order': 2,
                   'reference3d_order': 2,
                   'reference3d_excitation': 'periodic_ports',
                   'reference3d_mesh':'standard','reference3d_max_port_modes':121,
                   'out_of_core':'auto','solver_memory_mb':0.,
                   'assembly_memory_mode':'default',
                   'strip_boundary': 'periodic_supercell', 'supercell_cells': 129,
                   'constraint_elimination': 'sparse',
                   'wavelength_elements': 8., 'feature_elements': 4.,
                   'mesh_scale': 1., 'mesh_order_factor': 1.,
                   'air_height_nm': 350., 'substrate_depth_nm': 350.,
                   'pml_nm': 250., 'pml_layers': 8,
                   'guard_nm': 400., 'extraction_depth_nm': 100.,
                   'samples_per_cell': 8, 'solver': 'PARDISO'},
        'locality': {'half_widths': [1, 2, 4, 8, 16, 32],
                     'reference_cells': 129, 'random_seeds': [405, 406, 407],
                     'field_tolerance': .01, 'numerical_tolerance': .005,
                     'reconstruction_tolerance': .03,
                     'validation_period_um': 2.,
                     'full_sweep': True},
        'database': {'half_width': 2, 'max_codes': 512, 'directory': 'database'},
        'propagation': {'source_step_nm': 50., 'target_grid_size': 64,
                        'target_half_width_nm': 600., 'contribution_cache_mb': 256},
        'optimization': {'algorithm': 'dbs', 'iterations': 5, 'seed': 405,
                         'population': 12, 'recompute_interval': 50,
                         'phase_offsets': [0., 1.5707963267948966],
                         'thresholds': [0.]},
        'resources': {'max_worker_rss_gb': 4., 'reserve_ram_gb': 1.5,
                      'max_array_gb': 2., 'max_database_gb': 100.},
    }


def validate_config(cfg):
    schema = default_config()
    unknown = set(cfg)-set(schema)-{'si'}
    if unknown:
        raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
    for section, defaults in schema.items():
        if isinstance(defaults, dict):
            if not isinstance(cfg.get(section), dict):
                raise ValueError(f'Missing configuration section {section}')
            unknown = set(cfg[section])-set(defaults)
            if unknown:
                raise ValueError(f'Unknown {section} parameters: {sorted(unknown)}')
    if cfg['schema_version'] != 1:
        raise ValueError('Unsupported schema_version')
    p, g, t, s = (cfg[k] for k in ('physics', 'geometry', 'target', 'comsol'))
    for section, keys in [('physics', ['wavelength_nm', 'incident_n', 'substrate_n',
                                       'ring_n', 'amplitude_V_per_m']),
                          ('geometry', ['period_um', 'cell_width_nm', 'ring_height_nm']),
                          ('target', ['focal_depth_um']),
                          ('comsol', ['wavelength_elements', 'feature_elements', 'mesh_scale',
                                      'mesh_order_factor', 'air_height_nm', 'substrate_depth_nm',
                                      'pml_nm', 'guard_nm', 'extraction_depth_nm']),
                          ('resources', ['max_worker_rss_gb', 'reserve_ram_gb',
                                         'max_array_gb', 'max_database_gb'])]:
        for key in keys:
            value = cfg[section][key]
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{section}.{key} must be finite and positive')
    if p['direction'] != '-z' or p['polarization'] != 'x':
        raise ValueError('This project supports normal -z x-polarized plane-wave illumination')
    if p['substrate_model'] not in ('halfspace', 'finite'):
        raise ValueError('Confirm physics.substrate_model: halfspace or finite')
    if p['substrate_model'] == 'finite':
        d = p['substrate_thickness_um']
        if d is None or not math.isfinite(d) or d <= t['focal_depth_um']:
            raise ValueError('Finite substrate must extend beyond the internal focal depth')
        raise ValueError('Finite backside reflection requires a separately validated layered backend; use confirmed halfspace')
    for key in ('substrate_kappa', 'ring_kappa'):
        if not math.isfinite(p[key]) or p[key] < 0:
            raise ValueError('Passive kappa must be finite and nonnegative')
    if s['extraction_depth_nm'] >= s['substrate_depth_nm']:
        raise ValueError('Extraction plane must be inside the physical substrate, before PML')
    if s['strip_boundary'] != 'periodic_supercell':
        raise ValueError('Only validated periodic_supercell strip boundaries are supported')
    if s['constraint_elimination'] not in ('auto', 'sparse'):
        raise ValueError('constraint_elimination must be auto or sparse')
    if s.get('reference3d_excitation','scattered_legacy') not in ('scattered_legacy','periodic_ports'):
        raise ValueError('reference3d_excitation must be scattered_legacy or periodic_ports')
    if s.get('reference3d_mesh','standard') not in ('standard','uniform_swept'):
        raise ValueError('reference3d_mesh must be standard or uniform_swept')
    if type(s.get('reference3d_max_port_modes',121)) is not int or s.get('reference3d_max_port_modes',121)<2:
        raise ValueError('reference3d_max_port_modes must be an integer>=2')
    if s.get('out_of_core','auto') not in ('auto','on','off'):
        raise ValueError('out_of_core must be auto, on or off')
    if not math.isfinite(s.get('solver_memory_mb',0.)) or s.get('solver_memory_mb',0.)<0:
        raise ValueError('solver_memory_mb must be finite and nonnegative')
    if s.get('assembly_memory_mode','default') not in ('default','off','matrix','vector','all'):
        raise ValueError('Invalid assembly_memory_mode')
    for key in ('cores', 'pml_layers', 'samples_per_cell', 'field_order', 'reference3d_order', 'supercell_cells'):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f'comsol.{key} must be a positive integer')
    if s['supercell_cells'] < 2*cfg['database']['half_width']+1:
        raise ValueError('supercell_cells must contain the response window')
    if s['field_order'] not in (1, 2, 3, 4):
        raise ValueError('field_order must be 1..4')
    if s['reference3d_order'] not in (2, 3, 4):
        raise ValueError('reference3d_order must be 2..4 and requires convergence validation')
    for key in ('field_tolerance', 'numerical_tolerance', 'reconstruction_tolerance'):
        if not 0 < cfg['locality'][key] < 1:
            raise ValueError(f'Invalid locality.{key}')
    for k in cfg['locality']['half_widths']+[cfg['database']['half_width']]:
        if type(k) is not int or k < 1:
            raise ValueError('Window half widths must be positive integers')
    reference_cells = cfg['locality']['reference_cells']
    if type(reference_cells) is not int or reference_cells % 2 != 1:
        raise ValueError('reference_cells must be a positive odd integer for a centered window')
    if reference_cells < 2*max(cfg['locality']['half_widths']+[cfg['database']['half_width']])+1:
        raise ValueError('reference_cells must cover the largest tested window')
    if s['supercell_cells'] < reference_cells:
        raise ValueError('supercell_cells must contain reference_cells so K comparisons keep a fixed period')
    diameters = t['disk_diameters_nm']
    if len(diameters) != 2 or not 0 < diameters[0] < diameters[1]:
        raise ValueError('Two increasing positive target diameters are required')
    if diameters[-1] > g['period_um']*1000:
        raise ValueError('Target disk must fit within one square period')
    if t['objective'] not in ('eta_500', 'eta_1000', 'weighted', 'pareto'):
        raise ValueError('Unknown target objective')
    if len(t['weights']) != 2 or any(not math.isfinite(w) or w < 0 for w in t['weights']):
        raise ValueError('Target weights must be two finite nonnegative values')
    if t['objective'] == 'weighted' and sum(t['weights']) <= 0:
        raise ValueError('Weighted objective needs at least one positive weight')
    from .geometry.coding import cell_count
    pattern = g['binary_pattern']
    if pattern is not None and (len(pattern) != cell_count(g['period_um']*1e-6, g['cell_width_nm']*1e-9)
                                or set(pattern)-{'0', '1'}):
        raise ValueError('binary_pattern must cover every radial cell through the square corners')
    if not math.isfinite(cfg['propagation']['source_step_nm']) or cfg['propagation']['source_step_nm'] <= 0:
        raise ValueError('source_step_nm must be finite and positive')
    for key in ('recompute_interval', 'iterations', 'population'):
        if type(cfg['optimization'][key]) is not int or cfg['optimization'][key] < 1:
            raise ValueError(f'optimization.{key} must be a positive integer')
    ngrid = math.ceil(g['period_um']*1000/cfg['propagation']['source_step_nm'])
    actual_step_nm = g['period_um']*1000/ngrid
    if actual_step_nm >= p['wavelength_nm']/(2*p['substrate_n']):
        raise ValueError('Source grid violates substrate propagating-wave Nyquist sampling')
    if cfg['propagation']['target_half_width_nm'] < diameters[-1]/2:
        raise ValueError('Target grid must cover both integration disks')
    if type(cfg['propagation']['target_grid_size']) is not int or cfg['propagation']['target_grid_size'] < 4:
        raise ValueError('target_grid_size must be an integer >=4')
    return cfg


def normalized(cfg):
    cfg = deepcopy(cfg)
    validate_config(cfg)
    p, g, t, s = (cfg[k] for k in ('physics', 'geometry', 'target', 'comsol'))
    cfg['si'] = {'period_m': g['period_um']*1e-6, 'cell_width_m': g['cell_width_nm']*1e-9,
                 'height_m': g['ring_height_nm']*1e-9, 'wavelength_m': p['wavelength_nm']*1e-9,
                 'focal_depth_m': t['focal_depth_um']*1e-6,
                 'extraction_depth_m': s['extraction_depth_nm']*1e-9,
                 'disk_radii_m': [d*.5e-9 for d in t['disk_diameters_nm']]}
    return cfg


def load_config(path):
    supplied = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    cfg = default_config()
    for key, value in supplied.items():
        if isinstance(cfg.get(key), dict) and isinstance(value, dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    # A historical file without the explicit new switch describes the old
    # scattered model. Never silently reinterpret a saved configuration.
    if 'reference3d_excitation' not in supplied.get('comsol',{}):
        cfg['comsol']['reference3d_excitation']='scattered_legacy'
    return normalized(cfg)


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def response_signature(cfg):
    """Planar local response signature, independent of global pitch and focus.

    A periodic3D source is signed separately by its complete task snapshot.
    Changing pitch still invalidates target contributions and validation scope.
    """
    return signature({'schema': 1, 'convention': '+iwt,-z,cartesian', 'physics': cfg['physics'],
                      'geometry': {k: v for k, v in cfg['geometry'].items() if k not in ('binary_pattern', 'period_um')},
                      'comsol': {k: v for k, v in cfg['comsol'].items() if k not in ('cores', 'solver','reference3d_excitation','reference3d_mesh','reference3d_max_port_modes','out_of_core','solver_memory_mb','assembly_memory_mode')}})


def target_signature(cfg):
    return signature({'response': response_signature(cfg), 'target': cfg['target'],
                      'geometry': cfg['geometry'], 'propagation': cfg['propagation']})


def geometry_signature(cfg):
    return signature({k: v for k, v in cfg['geometry'].items() if k != 'binary_pattern'})


def validation_signature(cfg):
    """The evidence contract, distinct from reusable response physics."""
    return signature({'validation_protocol': 3, 'response': response_signature(cfg), 'geometry': geometry_signature(cfg),
                      'reference3d_excitation':cfg['comsol'].get('reference3d_excitation','scattered_legacy'),
                      'reference3d_mesh':cfg['comsol'].get('reference3d_mesh','standard'),
                      'locality': cfg['locality'], 'target': cfg['target'],
                      'propagation': cfg['propagation'], 'database_half_width': cfg['database']['half_width']})


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    # Windows readers can briefly deny FILE_SHARE_DELETE on the old file.
    # Keep the previous valid state intact and retry the same atomic replace;
    # persistent ACL/permission failures still surface after a bounded wait.
    import time
    for attempt in range(11):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt==10:raise
            time.sleep(.05)
