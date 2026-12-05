"""Uniform-only structured-mesh planning; no COMSOL process is started."""
import pytest


def test_uniform_ones_plan_has_five_stacked_domains_and_low_hex_count():
    from solopt.comsol_backend.structured_control import stack_plan
    from solopt.configuration import load_config
    cfg = load_config('configs/local_validation.json')
    plan = stack_plan(cfg, '111', transverse_elements=2, layers_per_domain=40)
    assert plan['z_interfaces_m'] == pytest.approx([-450e-9, -250e-9, 0., 150e-9, 400e-9, 600e-9])
    assert plan['expected_stack_domains'] == 5
    assert plan['expected_hex_elements'] == 800
    assert plan['source_face']['entity_dimension'] == 2
    assert plan['source_edges']['entity_dimension'] == 1
    assert plan['source_face']['bounds_m']['zmin'] < -450e-9
    assert plan['source_face']['bounds_m']['zmax'] > -450e-9
    assert plan['preserve_physics'] == ['pcx', 'pcy']
    assert not plan['run_solver']


def test_uniform_mesh_rejects_patterned_or_wrong_coverage_before_mutation():
    from solopt.comsol_backend.structured_control import stack_plan
    from solopt.configuration import load_config
    cfg = load_config('configs/local_validation.json')
    with pytest.raises(ValueError, match='uniform'):
        stack_plan(cfg, '010')
    with pytest.raises(ValueError, match='cover'):
        stack_plan(cfg, '11')
    with pytest.raises(ValueError, match='transverse'):
        stack_plan(cfg, '111', transverse_elements=3)


def test_uniform_zeros_omit_relief_interface_and_need_four_domains():
    from solopt.comsol_backend.structured_control import stack_plan
    from solopt.configuration import load_config
    plan = stack_plan(load_config('configs/local_validation.json'), '000', transverse_elements=1)
    assert plan['z_interfaces_m'] == pytest.approx([-450e-9, -250e-9, 0., 400e-9, 600e-9])
    assert plan['expected_stack_domains'] == 4
    assert plan['expected_hex_elements'] == 160

