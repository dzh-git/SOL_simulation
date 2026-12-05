"""Area and Maxwell-power tests independent of a COMSOL or local database."""
import numpy as np
import pytest
from scipy.constants import physical_constants

import solopt.objectives.power as power

Z0 = physical_constants["characteristic impedance of vacuum"][0]


def test_exact_circle_pixel_intersection_sums_to_area_on_coarse_grid():
    x = np.arange(-4, 5)*.2e-6
    y = np.arange(-3, 4)*.3e-6
    for radius in (.137e-6, .5e-6, .777e-6):
        w = power.disk_weights(x, y, radius)
        assert w.shape == (len(y), len(x))
        assert np.all(w >= 0)
        assert np.all(w <= .2e-6*.3e-6*(1+1e-12))
        assert w.sum() == pytest.approx(np.pi*radius**2, rel=2e-11)
        assert np.count_nonzero((w > 0) & (w < .2e-6*.3e-6)) > 0


def test_four_pixels_each_cover_one_quarter_of_circle():
    radius = .25e-6
    x = y = np.array([-.5e-6, .5e-6])
    w = power.disk_weights(x, y, radius)
    np.testing.assert_allclose(w, np.pi*radius**2/4, rtol=1e-11)


def test_uniform_interface_analytic_transmission_and_fixed_incident_disk_eta():
    n, period = 2.544217266837, 160e-6
    t = 2/(1+n)
    E = np.zeros((3, 16, 20), complex)
    H = E.copy()
    E[0] = t
    H[1] = -n*t/Z0
    pin = period**2/(2*Z0)
    transmission = 4*n/(1+n)**2
    assert power.periodic_plane_power(E, H, period)/pin == pytest.approx(transmission)
    x = (np.arange(20)+.5)*period/20-period/2
    y = (np.arange(16)+.5)*period/16-period/2
    radii = [.25e-6, .5e-6]
    result = power.disk_powers(E, H, x, y, radii, pin)
    np.testing.assert_allclose(result["powers_W"], n*t*t/(2*Z0)*np.pi*np.square(radii), rtol=1e-11)
    np.testing.assert_allclose(result["eta"], transmission*np.pi*np.square(radii)/period**2, rtol=1e-11)


def test_upward_local_energy_is_negative_and_is_never_clipped():
    E = np.zeros((3, 5, 5), complex)
    H = E.copy()
    E[0] = 1.
    H[1] = +1./Z0
    assert np.all(power.downward_poynting(E, H) < 0)
    x = y = np.linspace(-1e-6, 1e-6, 5)
    result = power.disk_powers(E, H, x, y, [.5e-6], 1.)
    assert result["powers_W"][0] < 0 and result["eta"][0] < 0


def test_e_h_interference_is_retained_in_power():
    E = np.array([1.+2j, .3-.7j, 0.])[:, None, None]
    H = np.array([.4+.1j, -.2+.8j, 0.])[:, None, None]
    expected = -.5*np.real(E[0]*H[1].conj()-E[1]*H[0].conj())
    np.testing.assert_allclose(power.downward_poynting(E, H), expected)


def test_invalid_power_grid_and_incomplete_disk_are_rejected():
    with pytest.raises(ValueError):
        power.disk_weights([0., 1., 3.], [0., 1.], 1.)
    with pytest.raises(ValueError):
        power.disk_weights([0., 1.], [0., 1.], -1.)
    E = np.ones((3, 3, 3), complex)
    with pytest.raises(ValueError):
        power.disk_powers(E, E, [-1., 0., 1.], [-1., 0., 1.], [2.], 1.)
    with pytest.raises(ValueError):
        power.disk_powers(E, E, [-1., 0., 1.], [-1., 0., 1.], [.5], 0.)
