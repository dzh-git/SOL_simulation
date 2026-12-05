"""Analytic sampling checks, explicitly independent of COMSOL provenance."""
import numpy as np


def test_uniform_analytic_field_passes_source_and_disk_grid_refinement():
    from solopt.configuration import load_config
    from solopt.comsol_backend.background import uniform_transmitted
    from solopt.coupling.experiments import propagation_sampling_check
    cfg = load_config('configs/local_validation.json')
    data = {}
    for suffix, size in [('', 10), ('_fine', 20)]:
        e, h = uniform_transmitted(cfg['comsol']['extraction_depth_nm']*1e-9, cfg)
        data['E'+suffix] = np.broadcast_to(e[:, None, None], (3, size, size)).copy()
        data['H'+suffix] = np.broadcast_to(h[:, None, None], (3, size, size)).copy()
    axis = (np.arange(24)+.5)*300e-9/24-150e-9
    value = propagation_sampling_check(data, cfg, axis, 1.)
    assert value['passed']
    assert value['source_field_E_relative'] < 1e-12
    assert value['power_quadrature']['passed']


def test_missing_refined_source_is_unavailable_not_a_pass():
    from solopt.configuration import load_config
    from solopt.coupling.experiments import propagation_sampling_check
    cfg = load_config('configs/local_validation.json')
    result = propagation_sampling_check({}, cfg, np.linspace(-1, 1, 10), 1.)
    assert not result['passed']
    assert result['status'] == 'unavailable'
