import copy
import pytest


def test_thin_substrate_cannot_contain_internal_focus():
    from solopt.configuration import default_config, validate_config
    cfg = default_config()
    cfg['physics']['substrate_model'] = 'finite'
    cfg['physics']['substrate_thickness_um'] = 0.4
    with pytest.raises(ValueError, match='focal'):
        validate_config(cfg)


def test_unknown_substrate_is_not_silently_assumed():
    from solopt.configuration import default_config, validate_config
    cfg = default_config()
    cfg['physics']['substrate_model'] = 'pending'
    with pytest.raises(ValueError, match='substrate_model'):
        validate_config(cfg)


def test_target_change_reuses_response_but_invalidates_target_cache():
    from solopt.configuration import default_config, response_signature, target_signature
    cfg = default_config()
    changed = copy.deepcopy(cfg)
    changed['target']['focal_depth_um'] = 400
    assert response_signature(changed) == response_signature(cfg)
    assert target_signature(changed) != target_signature(cfg)
    changed['physics']['substrate_n'] += 0.01
    assert response_signature(changed) != response_signature(cfg)


def test_unknown_parameter_and_bad_sampling_are_rejected():
    from solopt.configuration import default_config, validate_config
    cfg = default_config()
    cfg['physics']['substrate_model'] = 'halfspace'
    cfg['geometry']['cell_wdith_nm'] = 100
    with pytest.raises(ValueError, match='Unknown'):
        validate_config(cfg)
    del cfg['geometry']['cell_wdith_nm']
    cfg['propagation']['source_step_nm'] = 100
    with pytest.raises(ValueError, match='Nyquist'):
        validate_config(cfg)


@pytest.mark.parametrize('reference,supercell', [(128, 129), (129, 65)])
def test_reference_and_window_comparisons_keep_one_fixed_supercell(reference, supercell):
    from solopt.configuration import default_config, validate_config
    cfg = default_config()
    cfg['physics']['substrate_model'] = 'halfspace'
    cfg['locality']['reference_cells'] = reference
    cfg['comsol']['supercell_cells'] = supercell
    with pytest.raises(ValueError, match='reference_cells|supercell_cells'):
        validate_config(cfg)


def test_explicit_binary_pattern_is_the_first_optimization_seed():
    from solopt.cli import _seeds
    from solopt.configuration import load_config
    from pathlib import Path
    cfg = load_config(Path(__file__).parents[1]/'configs/local_validation.json')
    cfg['geometry']['binary_pattern'] = '101'
    assert _seeds(cfg)[0] == '101'
