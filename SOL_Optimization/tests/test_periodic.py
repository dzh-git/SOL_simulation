"""Analytic Maxwell tests: reversing signs, dropping H, or miscentring FFT fails."""
import numpy as np
import pytest
from scipy.constants import c, mu_0

import solopt.propagation.periodic as periodic

LAMBDA = 405e-9
N_GAN = 2.544217266837
OMEGA_MU = 2 * np.pi * c / LAMBDA * mu_0


def axes(period, shape):
    ny, nx = shape
    return ((np.arange(nx) + .5) * period / nx - period / 2,
            (np.arange(ny) + .5) * period / ny - period / 2)


def plane_wave(period, shape, order=(0, 0), polarization="TE", direction=-1,
               amplitude=1., index=N_GAN):
    """Independent physical exp(-i k.r) exact single-mode Maxwell solution."""
    x, y = axes(period, shape)
    qx, qy = 2 * np.pi * np.array(order) / period
    k = 2 * np.pi * index / LAMBDA
    beta = np.sqrt(k*k - qx*qx - qy*qy + 0j)
    if beta.imag > 0:
        beta = -beta
    q = np.hypot(qx, qy)
    if polarization == "TE":
        e = np.array([-qy/q, qx/q, 0]) if q else np.array([1., 0, 0])
    else:
        e = np.array([qx/q, qy/q, -direction*q/beta])
    e = e.astype(complex) * amplitude
    h = np.cross([qx, qy, direction*beta], e) / OMEGA_MU
    phase = np.exp(-1j*(qx*x[None, :] + qy*y[:, None]))
    return e[:, None, None]*phase, h[:, None, None]*phase, beta, e, h


@pytest.mark.parametrize("shape", [(16, 18), (15, 17)])
@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_integer_oblique_wave_keeps_e_h_phase_and_longitudinal_fields(shape, polarization):
    period = 2e-6
    E, H, beta, _, _ = plane_wave(period, shape, (2, -1), polarization)
    propagator = periodic.PeriodicPropagator(E, H, period, LAMBDA, N_GAN)
    actual_e, actual_h = propagator.fields(0.73e-6)
    phase = np.exp(-1j*beta*.73e-6)
    np.testing.assert_allclose(actual_e, E*phase, atol=2e-13)
    np.testing.assert_allclose(actual_h, H*phase, atol=2e-15)
    assert propagator.diagnostics["upward_propagating_E2_fraction"] < 1e-25


def test_total_e_h_separates_upward_and_downward_coherent_waves():
    args = (2e-6, (14, 16), (1, 2), "TM")
    Ed, Hd, beta, _, _ = plane_wave(*args, amplitude=.7+.2j)
    Eu, Hu, _, _, _ = plane_wave(*args, direction=1, amplitude=.3-.1j)
    propagator = periodic.PeriodicPropagator(Ed+Eu, Hd+Hu, args[0], LAMBDA, N_GAN)
    E, H = propagator.fields(.2e-6)
    np.testing.assert_allclose(E, Ed*np.exp(-1j*beta*.2e-6), atol=3e-13)
    np.testing.assert_allclose(H, Hd*np.exp(-1j*beta*.2e-6), atol=3e-15)
    expected = abs(.3-.1j)**2/(abs(.7+.2j)**2+abs(.3-.1j)**2)
    assert propagator.diagnostics["upward_propagating_E2_fraction"] == pytest.approx(expected)


def test_evanescent_outgoing_wave_decays_instead_of_growing():
    E, H, beta, _, _ = plane_wave(.3e-6, (16, 16), (2, 0))
    assert beta.imag < 0
    prop = periodic.PeriodicPropagator(E, H, .3e-6, LAMBDA, N_GAN)
    actual_e, actual_h = prop.fields(20e-9)
    np.testing.assert_allclose(actual_e, E*np.exp(-1j*beta*20e-9), atol=1e-13)
    np.testing.assert_allclose(actual_h, H*np.exp(-1j*beta*20e-9), atol=2e-15)


def test_passive_complex_index_attenuates_and_preserves_impedance():
    index = N_GAN-.03j
    E, H, beta, _, _ = plane_wave(2e-6, (12, 12), index=index)
    actual_e, actual_h = periodic.PeriodicPropagator(E, H, 2e-6, LAMBDA, index).fields(.5e-6)
    expected = np.exp(-1j*beta*.5e-6)
    assert abs(expected) < 1
    np.testing.assert_allclose(actual_e, E*expected, atol=1e-13)
    np.testing.assert_allclose(actual_h, H*expected, atol=1e-15)


@pytest.mark.parametrize("shape", [(10, 12), (9, 11)])
def test_czt_uniform_roi_agrees_with_independent_small_discrete_sum(shape):
    period = 1.8e-6
    rng = np.random.default_rng(405)
    target_x = np.linspace(-.23e-6, .31e-6, 13)
    target_y = np.linspace(-.18e-6, .27e-6, 8)
    expected_e = np.zeros((3, len(target_y), len(target_x)), complex)
    expected_h = expected_e.copy()
    E = np.zeros((3, *shape), complex)
    H = E.copy()
    for order in ((0, 0), (2, -1), (-3, 2), (1, 3)):
        for polarization in ("TE", "TM") if order != (0, 0) else ("TE",):
            amplitude = rng.normal()+1j*rng.normal()
            e, h, beta, ev, hv = plane_wave(period, shape, order, polarization, amplitude=amplitude)
            E += e
            H += h
            qx, qy = 2*np.pi*np.array(order)/period
            phase = np.exp(-1j*(qx*target_x[None, :]+qy*target_y[:, None]+beta*.4e-6))
            expected_e += ev[:, None, None]*phase
            expected_h += hv[:, None, None]*phase
    prop = periodic.PeriodicPropagator(E, H, period, LAMBDA, N_GAN)
    actual_e, actual_h = prop.fields(.4e-6, target_x, target_y)
    np.testing.assert_allclose(actual_e, expected_e, atol=2e-12)
    np.testing.assert_allclose(actual_h, expected_h, atol=2e-14)
    x, y = axes(period, shape)
    zoom_e, zoom_h = prop.fields(.4e-6, x, y)
    native_e, native_h = prop.fields(.4e-6)
    np.testing.assert_allclose(zoom_e, native_e, atol=2e-12)
    np.testing.assert_allclose(zoom_h, native_h, atol=2e-14)


def test_positive_spectral_compensation_focuses_at_fixed_depth():
    period, shape, depth = 2e-6, (16, 16), .35e-6
    E = np.zeros((3, *shape), complex)
    H = E.copy()
    expected = np.zeros(3, complex)
    for order in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        e, h, beta, ev, _ = plane_wave(period, shape, order)
        compensation = np.exp(+1j*beta*depth)
        E += e*compensation
        H += h*compensation
        expected += ev
    e, _ = periodic.PeriodicPropagator(E, H, period, LAMBDA, N_GAN).fields(depth, [0.], [0.])
    np.testing.assert_allclose(e[:, 0, 0], expected, atol=1e-12)


def test_grazing_mode_is_explicitly_reported_not_divided_by_zero():
    # At n=1, L=lambda gives qx=k for order=1.
    E = np.zeros((3, 8, 8), complex)
    E[1] = np.exp(-2j*np.pi*np.arange(8)[None, :]/8)
    H = E.copy()*0
    prop = periodic.PeriodicPropagator(E, H, LAMBDA, LAMBDA, 1.)
    e, h = prop.fields(0.)
    assert np.isfinite(e).all() and np.isfinite(h).all()
    assert prop.diagnostics["discarded_grazing_E2_fraction"] > .99


def test_invalid_depth_and_nonuniform_target_are_rejected():
    E, H, *_ = plane_wave(2e-6, (8, 8))
    prop = periodic.PeriodicPropagator(E, H, 2e-6, LAMBDA, N_GAN)
    for depth in (-1e-9, np.nan):
        with pytest.raises(ValueError):
            prop.fields(depth)
    with pytest.raises(ValueError):
        prop.fields(0., [0., 1e-8, 4e-8], [0.])
    with pytest.raises(ValueError):
        prop.fields(0., [0.])
    with pytest.raises(ValueError):
        periodic.PeriodicPropagator(E, H, 2e-6, LAMBDA, N_GAN+.01j)


def test_inconsistent_exported_longitudinal_e_and_h_are_reported():
    E, H, *_ = plane_wave(2e-6, (12, 14), (1, 2), "TM")
    E[2] += .3
    H[2] += .003j
    prop = periodic.PeriodicPropagator(E, H, 2e-6, LAMBDA, N_GAN)
    assert prop.diagnostics["input_longitudinal_E_relative_residual"] > .1
    assert prop.diagnostics["input_longitudinal_H_relative_residual"] > .1
