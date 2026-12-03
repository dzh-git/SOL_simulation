import importlib
import copy
from pathlib import Path
import pytest


def test_merged_disk_rings_and_gaps():
    spec = importlib.util.find_spec('geometry')
    assert spec is not None, 'geometry module missing'
    rings = importlib.import_module('geometry').parse_pattern('11001011', 100e-9)
    assert [(r['start_cell'], r['end_cell']) for r in rings] == [(0, 2), (4, 5), (6, 8)]
    assert rings[0]['inner_radius_m'] == 0
    assert rings[1]['gap_before_m'] == pytest.approx(200e-9)
    assert rings[2]['outer_radius_m'] == pytest.approx(800e-9)


def test_all_zero_and_invalid():
    assert importlib.util.find_spec('geometry') is not None
    parse = importlib.import_module('geometry').parse_pattern
    assert parse('000', 1e-7) == []
    for pattern in ('', '012', '1 0'):
        with pytest.raises(ValueError):
            parse(pattern, 1e-7)


def test_config_rejects_unphysical_extract_and_unknown_keys(tmp_path):
    assert importlib.util.find_spec('configuration') is not None
    mod = importlib.import_module('configuration')
    cfg = mod.load_config(Path(__file__).parents[1] / 'config.json')
    bad = copy.deepcopy(cfg)
    bad['simulation']['extraction_z_nm'] = 100
    with pytest.raises(ValueError, match='extraction'):
        mod.validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad['propagation']['typo'] = 1
    with pytest.raises(ValueError, match='Unknown'):
        mod.validate_config(bad)


def test_sampling_support_and_nested_finite_values_are_checked():
    from configuration import load_config,validate_config
    cfg=load_config('config.json')
    for section,key,value in [('simulation','nearfield_step_nm',1e6),
                              ('propagation','grid_step_nm',10.),
                              ('propagation','focus_min_prominence',-1.),
                              ('validation','observation_z_nm',[float('nan')]),
                              ('validation','power_relative_tolerance',-0.1)]:
        bad=copy.deepcopy(cfg); bad[section][key]=value
        with pytest.raises(ValueError): validate_config(bad)


def test_lossy_material_mesh_resolves_field_decay_length():
    from comsol_builder import material_mesh_size
    import numpy as np
    wavelength=633e-9
    assert material_mesh_size(wavelength,1.5,0.,8.,4.,0.5)==pytest.approx(wavelength/1.5/8*0.5)
    assert material_mesh_size(wavelength,1.5,10.,8.,4.,0.5)==pytest.approx(wavelength/(2*np.pi*10)/4*0.5)
