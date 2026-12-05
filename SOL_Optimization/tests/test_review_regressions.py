"""Adversarial engineering tests; no synthetic field is labeled COMSOL data."""
from copy import deepcopy
import json
import numpy as np
import pytest


def config():
    from solopt.configuration import default_config, normalized
    value = default_config()
    value['physics']['substrate_model'] = 'halfspace'
    return normalized(value)


@pytest.mark.parametrize('section,key,value', [
    ('database', 'half_width', 1), ('locality', 'field_tolerance', .02),
    ('locality', 'validation_period_um', 4.), ('target', 'focal_depth_um', 400.),
    ('propagation', 'source_step_nm', 25.)])
def test_validation_contract_cannot_be_reused_after_relevant_changes(section, key, value):
    from solopt.configuration import validation_signature
    cfg = config()
    changed = deepcopy(cfg)
    changed[section][key] = value
    assert validation_signature(changed) != validation_signature(cfg)


def test_absolute_bad_power_balance_is_not_hidden_by_zero_sensitivity():
    from solopt.coupling.experiments import audit_acceptance
    record = {'incident_power': 1., 'transmission': .8, 'reflection': .5,
              'side_outward': [0., 0.], 'side_net': 0., 'absorption': 0.,
              'closed_box_residual': .3, 'balance_relative': .3}
    result = audit_acceptance(record, .005)
    assert not result['passed']
    assert result['balance_relative'] == pytest.approx(.3)


def test_periodic_side_pair_mismatch_invalidates_power_audit():
    from solopt.coupling.experiments import audit_acceptance
    record = {'incident_power': 1., 'transmission': .8, 'reflection': .2,
              'side_outward': [.2, -.1, -.2, .1], 'side_net': 0., 'absorption': 0.,
              'closed_box_residual': 0., 'balance_relative': 0.}
    assert not audit_acceptance(record, .005)['passed']


def test_narrow_corner_error_cannot_hide_in_global_norm():
    from solopt.coupling.experiments import regional_field_errors
    size, period = 100, 1.
    axis = (np.arange(size)+.5)/size-.5
    exact = np.ones((3, size, size), complex)
    predicted = exact.copy()
    predicted[:, 0, 0] = 0.
    result = regional_field_errors(predicted, exact, axis, axis, period, .02)
    assert result['global'] < .03
    assert result['corner'] > .1


def test_retry_uses_new_attempt_and_preserves_old_solved_state(tmp_path):
    from solopt.comsol_backend.worker import prepare_attempt
    cfg = config()
    first, _ = prepare_attempt(cfg, tmp_path/'job', 'planar', '010', resume=False)
    saved = first/'solved_TE.mph'
    saved.write_bytes(b'UNIT TEST checkpoint, not a COMSOL model')
    second, _ = prepare_attempt(cfg, tmp_path/'job', 'planar', '010', resume=True)
    assert first != second
    assert saved.read_bytes() == b'UNIT TEST checkpoint, not a COMSOL model'
    assert not (second/'solved_TE.mph').exists()
