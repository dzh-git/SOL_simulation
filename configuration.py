"""Strict configuration validation; all public lengths use explicit nm suffixes."""
from pathlib import Path
import json
import math
import copy

SCHEMA = {
    'geometry': 'binary_pattern cell_width_nm ring_height_nm substrate_thickness_nm substrate_radius_nm',
    'materials': 'ring_n ring_k substrate_n substrate_k incident_n exit_n',
    'illumination': 'wavelength_nm direction amplitude_V_per_m polarization beam_type waist_radius_nm waist_z_nm quadrature_order spectrum_tail_amplitude max_sin_theta',
    'simulation': 'radial_air_extension_nm input_air_nm output_air_nm pml_thickness_nm pml_layers extraction_z_nm extraction_radius_nm nearfield_step_nm elements_per_wavelength min_feature_elements mesh_scale solver cores comsol_version session map_step_nm',
    'propagation': 'z_min_nm z_max_nm z_step_nm observation_half_width_nm grid_size grid_step_nm zero_padding_factor evanescent directions edge_taper_fraction signal_radius_nm background_inner_radius_nm background_outer_radius_nm focus_min_enhancement focus_min_prominence focus_axis_dominance',
    'validation': 'observation_z_nm power_relative_tolerance field_relative_tolerance intensity_relative_tolerance focus_relative_tolerance fwhm_relative_tolerance sidelobe_relative_tolerance mesh_refinement_scale pml_thickness_scale domain_radius_scale extraction_shift_nm'
}

OPTIONAL_DEFAULTS={
    'simulation':{'electric_field_order':2,'mesh_order_factor':1.0,'out_of_core':'automatic','solver_memory_mb':0.0,
                  'assembly_memory_mode':'default','constraint_elimination':'auto'},
    'propagation':{'method':'fft','hankel_spectral_samples':0,'hankel_chunk_size':256,
                   'hankel_qmax_over_k':0.0,'hankel_spectral_oversampling':4.0,
                   'hankel_radial_step_nm':10.0,'hankel_inverse_cache_mb':512.0,
                   'hankel_phase_oversampling':4.0}
}


def normalize_optional_defaults(cfg):
    cfg=copy.deepcopy(cfg)
    for section,values in OPTIONAL_DEFAULTS.items():
        if section in cfg:
            for key,value in values.items(): cfg[section].setdefault(key,value)
    return cfg


def validate_config(cfg):
    cfg=normalize_optional_defaults(cfg)
    expected = set(SCHEMA) | {'case_label'}
    if set(cfg) != expected:
        raise ValueError(f'Unknown or missing configuration sections: {set(cfg) ^ expected}')
    for section, keys in SCHEMA.items():
        allowed=set(keys.split())|set(OPTIONAL_DEFAULTS.get(section,{}))
        if set(cfg[section]) != allowed:
            raise ValueError(f'Unknown or missing {section} keys: {set(cfg[section]) ^ allowed}')
        for key, value in cfg[section].items():
            if isinstance(value, (float, int)) and not isinstance(value, bool) and not math.isfinite(value):
                raise ValueError(f'Non-finite value {section}.{key}')
    g, m, i, s, p = (cfg[k] for k in ('geometry', 'materials', 'illumination', 'simulation', 'propagation'))
    from geometry import parse_pattern
    parse_pattern(g['binary_pattern'], g['cell_width_nm'] * 1e-9)
    for section, keys in ((g, ['cell_width_nm', 'ring_height_nm', 'substrate_thickness_nm', 'substrate_radius_nm']),
                          (i, ['wavelength_nm', 'amplitude_V_per_m', 'waist_radius_nm']),
                          (s, ['radial_air_extension_nm', 'input_air_nm', 'output_air_nm', 'pml_thickness_nm', 'nearfield_step_nm', 'elements_per_wavelength', 'min_feature_elements', 'mesh_scale', 'map_step_nm']),
                          (p, ['grid_step_nm', 'z_step_nm', 'signal_radius_nm', 'observation_half_width_nm'])):
        for key in keys:
            if section[key] <= 0:
                raise ValueError(f'{key} must be positive')
    for key in ('ring_n', 'substrate_n', 'incident_n', 'exit_n'):
        if m[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if min(m['ring_k'], m['substrate_k']) < 0:
        raise ValueError('Extinction coefficient must be nonnegative (passive media)')
    if m['incident_n'] != m['exit_n']:
        raise ValueError('Version 1 finite substrate requires equal incident_n and exit_n in the surrounding medium')
    if i['direction'] != '+z' or i['polarization'] not in ('x', 'y'):
        raise ValueError('Version 1 supports normal +z incidence, x or y linear polarization')
    if i['beam_type'] != 'projected_gaussian_spectrum':
        raise ValueError('Only the exact projected_gaussian_spectrum finite beam is supported')
    for section, key, lower in ((i, 'quadrature_order', 8), (s, 'pml_layers', 5), (s, 'cores', 1), (p, 'grid_size', 32), (p, 'zero_padding_factor', 1)):
        if type(section[key]) is not int or section[key] < lower:
            raise ValueError(f'{key} must be an integer >= {lower}')
    if not 0 < i['spectrum_tail_amplitude'] < 1 or not 0 < i['max_sin_theta'] < 1:
        raise ValueError('Invalid beam angular-spectrum cutoff')
    if s['solver'] not in ('PARDISO', 'MUMPS') or s['session'] != 'client-server':
        raise ValueError('Use PARDISO or MUMPS and client-server session')
    radius = len(g['binary_pattern']) * g['cell_width_nm']
    if g['substrate_radius_nm'] < radius:
        raise ValueError('substrate_radius_nm must cover the SOL')
    domain_r = g['substrate_radius_nm'] + s['radial_air_extension_nm']
    if not radius < s['extraction_radius_nm'] < domain_r:
        raise ValueError('extraction_radius_nm must extend beyond SOL and stay inside physical domain')
    if not g['ring_height_nm'] < s['extraction_z_nm'] < s['output_air_nm']:
        raise ValueError('extraction_z_nm must be above rings and below output PML')
    if p['z_min_nm'] < s['extraction_z_nm'] or p['z_max_nm'] <= p['z_min_nm']:
        raise ValueError('Propagation z range must start at/after extraction plane')
    if p['grid_size'] % 2:
        raise ValueError('grid_size must be even so the axis is sampled')
    if p['method'] not in ('fft','hankel'):
        raise ValueError('propagation.method must be fft or hankel')
    if p['method']=='fft' and (p['grid_size']//2-1)*p['grid_step_nm'] < s['extraction_radius_nm']:
        raise ValueError('FFT grid does not cover the nearfield extraction disk')
    if p['observation_half_width_nm'] >= p['grid_size'] * p['grid_step_nm'] / 2:
        raise ValueError('Observation window must fit the unpadded grid')
    if not 0 <= p['edge_taper_fraction'] < 0.5 or p['evanescent'] not in ('decay', 'discard') or p['directions'] not in ('forward', 'both'):
        raise ValueError('Invalid spectral/taper option')
    if not 0 < p['signal_radius_nm'] < p['background_inner_radius_nm'] < p['background_outer_radius_nm'] <= p['observation_half_width_nm']:
        raise ValueError('Signal/background regions must be disjoint and inside the observation window')
    if p['grid_step_nm'] > i['wavelength_nm'] / (2 * m['exit_n']):
        raise ValueError('grid_step_nm violates propagating-wave Nyquist criterion')
    if s['nearfield_step_nm'] > min(i['wavelength_nm']/(2*m['exit_n']),g['cell_width_nm']/2,g['ring_height_nm']/2):
        raise ValueError('nearfield_step_nm violates wavelength/feature Nyquist sampling')
    if p['focus_min_enhancement']<=0 or not 0<=p['focus_min_prominence']<=1 or not 0<p['focus_axis_dominance']<=1:
        raise ValueError('Invalid focus threshold')
    val=cfg['validation']; obs=val['observation_z_nm']
    if not isinstance(obs,list) or not obs or any(not isinstance(z,(int,float)) or not math.isfinite(z) or not s['extraction_z_nm']<z<s['output_air_nm'] for z in obs):
        raise ValueError('observation_z_nm must be nonempty finite planes after extraction and before PML')
    if obs!=sorted(set(obs)):
        raise ValueError('observation_z_nm must be strictly increasing')
    for key,value in val.items():
        if key.endswith('_tolerance') and not 0<value<1:
            raise ValueError(f'{key} must be between zero and one')
    if not 0<val['mesh_refinement_scale']<1 or val['pml_thickness_scale']<=1 or val['domain_radius_scale']<=1 or val['extraction_shift_nm']<=0:
        raise ValueError('Invalid convergence variation scale')
    if type(s['electric_field_order']) is not int or s['electric_field_order'] not in (1,2,3,4):
        raise ValueError('electric_field_order must be 1..4')
    if s['mesh_order_factor']<=0 or s['out_of_core'] not in ('automatic','on','off') or s['solver_memory_mb']<0:
        raise ValueError('Invalid mesh/solver memory option')
    if s['assembly_memory_mode'] not in ('default','off','matrix','vector','all'):
        raise ValueError('Invalid assembly_memory_mode')
    if s['constraint_elimination'] not in ('auto','sparse'):
        raise ValueError('Invalid constraint_elimination')
    if type(p['hankel_spectral_samples']) is not int or p['hankel_spectral_samples']<0 or (0<p['hankel_spectral_samples']<33):
        raise ValueError('hankel_spectral_samples must be 0 (auto) or >=33')
    if type(p['hankel_chunk_size']) is not int or p['hankel_chunk_size']<1:
        raise ValueError('hankel_chunk_size must be positive integer')
    if p['hankel_qmax_over_k']<0 or p['hankel_spectral_oversampling']<2 or p['hankel_radial_step_nm']<=0 or p['hankel_inverse_cache_mb']<0 or p['hankel_phase_oversampling']<2:
        raise ValueError('Invalid Hankel sampling/cache option')
    if p['method']=='hankel':
        cap=2*math.pi*m['exit_n']/i['wavelength_nm']*p['hankel_qmax_over_k'] if p['hankel_qmax_over_k']>0 else math.pi/p['grid_step_nm']
        cap=min(cap,math.pi/s['nearfield_step_nm'])
        if min(p['hankel_radial_step_nm'],p['grid_step_nm'])>math.pi/cap*(1+1e-12):
            raise ValueError('Hankel inverse radial sampling violates spectral Nyquist criterion')
    return cfg


def load_config(path='config.json'):
    return validate_config(json.loads(Path(path).read_text(encoding='utf-8')))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
