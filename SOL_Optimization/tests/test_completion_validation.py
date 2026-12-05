import numpy as np
from solopt.comsol_backend.background import Z0


def wave(n, size=12):
    e = np.zeros((3, size, size), complex)
    h = np.zeros_like(e)
    e[0] = 1
    h[1] = -n/Z0
    return e, h


def test_independent_fem_plane_check_detects_phase_error():
    from solopt.coupling.experiments import propagation_plane_check
    n, lam, period, distance = 2.5, 405e-9, .3e-6, 70e-9
    e, h = wave(n)
    phase = np.exp(-2j*np.pi*n/lam*distance)
    actual = {'E_fine':e, 'H_fine':h,
              'check_E':e*phase, 'check_H':h*phase, 'check_distance_m':distance}
    good = propagation_plane_check(actual, period, lam, n, .005)
    assert good['passed']
    actual['check_E'] = actual['check_E']*np.exp(.02j)
    bad = propagation_plane_check(actual, period, lam, n, .005)
    assert not bad['passed']
    assert .019 < bad['complex_E_relative'] < .021


def test_missing_independent_plane_cannot_pass():
    from solopt.coupling.experiments import propagation_plane_check
    result = propagation_plane_check({}, .3e-6, 405e-9, 2.5, .005)
    assert not result['passed']
    assert result['status'] == 'unavailable'
