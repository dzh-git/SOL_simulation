import numpy as np
import pytest
from scipy.constants import c, mu_0

from solopt.propagation.diagnostics import modal_plane, direct_orders, field_errors, lowpass_samples

LAM = 405e-9
INDEX = 2.544217266837


def wave(period, shape, order, upward=False):
    ny, nx = shape
    x = (np.arange(nx)+.5)*period/nx-period/2
    y = (np.arange(ny)+.5)*period/ny-period/2
    qx, qy = 2*np.pi*np.array(order)/period
    k = 2*np.pi*INDEX/LAM
    beta = np.sqrt(k*k-qx*qx-qy*qy+0j)
    if beta.imag > 0: beta = -beta
    sign = 1 if upward else -1
    e = np.array([.7+.2j, -.3+.1j, -sign*(qx*(.7+.2j)+qy*(-.3+.1j))/beta])
    h = np.cross([qx, qy, sign*beta], e)/(2*np.pi*c/LAM*mu_0)
    phase = np.exp(-1j*(qx*x[None, :]+qy*y[:, None]))
    return e[:, None, None]*phase, h[:, None, None]*phase, e, h, beta


@pytest.mark.parametrize('shape', [(14, 16), (13, 15)])
@pytest.mark.parametrize('order', [(0, 0), (1, -1), (4, 3)])
def test_physical_origin_projection_and_bidirectional_six_components(shape, order):
    period = .6e-6
    ed, hd, evd, hvd, beta = wave(period, shape, order)
    eu, hu, evu, hvu, _ = wave(period, shape, order, upward=True)
    E, H = ed+.17j*eu, hd+.17j*hu
    modes = modal_plane(E, H, period, LAM, INDEX)
    iy, ix = modes.index(order)
    np.testing.assert_allclose(modes.down_E[:, iy, ix], evd, atol=2e-13)
    np.testing.assert_allclose(modes.up_E[:, iy, ix], .17j*evu, atol=2e-13)
    np.testing.assert_allclose(modes.down_H[:, iy, ix], hvd, atol=2e-15)
    np.testing.assert_allclose(modes.up_H[:, iy, ix], .17j*hvu, atol=2e-15)
    direct = direct_orders(E, period, [order])[0]
    np.testing.assert_allclose(direct, modes.total_E[:, iy, ix], atol=2e-13)
    distance=7e-9
    pe, ph = modes.fields(distance, include_upward=True)
    np.testing.assert_allclose(pe, ed*np.exp(-1j*beta*distance)+.17j*eu*np.exp(1j*beta*distance), atol=3e-12)
    np.testing.assert_allclose(ph, hd*np.exp(-1j*beta*distance)+.17j*hu*np.exp(1j*beta*distance), atol=3e-14)


def test_fixed_scale_errors_do_not_divide_by_weak_components():
    reference=np.zeros((3, 4, 4),complex);reference[0]=2
    actual=reference.copy();actual[2]=.01
    metrics=field_errors(actual,reference,1.)
    assert metrics['relative_L2']==pytest.approx(.005)
    assert metrics['global_peak_normalized_max']==pytest.approx(.005)
    assert metrics['fixed_scale_max']==pytest.approx(.01)
    assert metrics['component_fixed_max']==pytest.approx([0.,0.,.01])


def test_lowpass_resampling_keeps_origin_and_avoids_nyquist_folding():
    e,h,*_=wave(.6e-6,(32,32),(1,-1))
    expected,*_=wave(.6e-6,(7,7),(1,-1))
    np.testing.assert_allclose(lowpass_samples(e,.6e-6,(7,7)),expected,atol=1e-12)
    high,*_=wave(.6e-6,(32,32),(4,0))
    assert np.linalg.norm(lowpass_samples(high,.6e-6,(7,7)))<1e-12


def test_diagnostics_reject_nonphysical_shape_and_nonfinite():
    with pytest.raises(ValueError):
        modal_plane(np.zeros((3,1,4)),np.zeros((3,1,4)),1e-6,LAM,INDEX)
    with pytest.raises(ValueError):
        field_errors(np.ones(3),np.ones(3),0.)
