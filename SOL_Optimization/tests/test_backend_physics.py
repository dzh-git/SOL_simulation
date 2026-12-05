import numpy as np
from scipy.constants import physical_constants


def test_interface_background_has_downward_flux_and_continuous_tangential_fields():
    from solopt.comsol_backend.background import interface_fields, native_to_cylindrical
    from solopt.configuration import default_config
    cfg = default_config()
    n = cfg['physics']['substrate_n']
    e, h = interface_fields(np.array([1e-16, -1e-16]), cfg, 'TM')
    assert np.allclose(e[:, 0], e[:, 1], atol=1e-8)
    assert np.allclose(h[:, 0], h[:, 1], atol=1e-10)
    ep, hp = native_to_cylindrical(e), native_to_cylindrical(h)
    assert np.all(.5*np.real(ep[0]*hp[1].conj()-ep[1]*hp[0].conj()) < 0)
    assert np.isclose(ep[0, 1], 2/(1+n))


def test_raised_uniform_interface_has_correct_global_phase():
    from solopt.comsol_backend.background import uniform_transmitted
    from solopt.configuration import default_config
    cfg = default_config()
    e0, _ = uniform_transmitted(100e-9, cfg, 0)
    eh, _ = uniform_transmitted(100e-9, cfg, 150e-9)
    expected = np.exp(-2j*np.pi/cfg['physics']['wavelength_nm']/1e-9 *
                      (cfg['physics']['substrate_n']-1)*150e-9)
    assert np.allclose(eh, e0*expected)
