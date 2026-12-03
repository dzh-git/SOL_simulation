import importlib
import numpy as np
import pytest
from scipy.constants import physical_constants


def test_beam_modes_axis_polarization_and_phase():
    assert importlib.util.find_spec('illumination') is not None
    from illumination import beam_modes
    from configuration import load_config
    cfg = load_config('config.json')
    z0 = cfg['illumination']['waist_z_nm'] * 1e-9
    E, H = beam_modes(np.array([0., 1e-10]), z0, cfg)
    assert E.shape == (2, 3, 2)
    np.testing.assert_allclose(E[:, 0, 0], 0.5, atol=1e-12)
    np.testing.assert_allclose(E[0, 1, 0], -0.5j, atol=1e-12)
    np.testing.assert_allclose(E[1, 1, 0], 0.5j, atol=1e-12)
    assert np.max(np.abs(E[:, 2, 0])) < 1e-12
    assert np.real(np.sum(E[:, 0, 0] * H[:, 1, 0].conj() - E[:, 1, 0] * H[:, 0, 0].conj())) > 0
    E2, _ = beam_modes(np.array([0.]), z0 + 1e-9, cfg)
    assert np.angle(E2[0, 0, 0]) < 0


def test_slab_transfer_multiple_reflections_conserves_power():
    assert importlib.util.find_spec('illumination') is not None
    from illumination import slab_coefficients
    for q in (0., 3e6, 6e6):
        for polarization in ('s', 'p'):
            r, t = slab_coefficients(q, 633e-9, 1., 1.5, 1., 400e-9, polarization)
            assert abs(r)**2 + abs(t)**2 == pytest.approx(1., abs=1e-12)
    _, t = slab_coefficients(0., 600e-9, 1., 1.5, 1., 200e-9, 's')
    assert t == pytest.approx(-1 + 0j, abs=1e-12)


def test_finite_beam_and_slab_reference_obey_maxwell_curl():
    from illumination import beam_modes,slab_transmitted_modes
    from configuration import load_config
    from scipy.constants import c,mu_0
    cfg=load_config('config.json')
    omega_mu=2*np.pi*c/(cfg['illumination']['wavelength_nm']*1e-9)*mu_0
    def cartesian(function,point):
        x,y,z=point; r=np.hypot(x,y); phi=np.arctan2(y,x)
        E,H=function(np.array([r]),z,cfg)
        fields=[]
        for F in (E,H):
            v=np.sum(F[:,:,0]*np.exp(-1j*np.array([1,-1])*phi)[:,None],axis=0)
            fields.append(np.array([v[0]*np.cos(phi)-v[1]*np.sin(phi),v[0]*np.sin(phi)+v[1]*np.cos(phi),v[2]]))
        return fields
    for function in (beam_modes,slab_transmitted_modes):
        for polarization in ('x','y'):
            cfg['illumination']['polarization']=polarization
            point=np.array([300e-9,200e-9,500e-9]); step=1e-10
            deriv=[]
            for k in range(3):
                delta=np.eye(3)[k]*step
                deriv.append((cartesian(function,point+delta)[0]-cartesian(function,point-delta)[0])/(2*step))
            curl=np.array([deriv[1][2]-deriv[2][1],deriv[2][0]-deriv[0][2],deriv[0][1]-deriv[1][0]])
            expected=-1j*omega_mu*cartesian(function,point)[1]
            # Stable norm criterion: exact-zero Cartesian components have FD cancellation noise.
            assert np.linalg.norm(curl-expected)/np.linalg.norm(expected)<1e-6
