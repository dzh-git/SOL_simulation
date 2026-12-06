import numpy as np
from solopt.coupling import grid_vie
from scipy.constants import c,mu_0


def kwargs(mask,z_cells=32):
    return dict(period_m=200e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.544217266837,relief_index=2.544217266837,
        material_fraction=mask,z_cells=z_cells,relative_tolerance=1e-7)


def test_empty_relief_returns_exact_flat_interface_without_fitted_fields():
    s=grid_vie.GridVIE(**kwargs(np.zeros((8,8))))
    out=s.outgoing_substrate(100e-9)
    iz=np.flatnonzero((out.qx==0)&(out.qy==0))[0]
    expected=2/(1+s.ng)*np.exp(-1j*2*np.pi*s.ng/s.wavelength_m*100e-9)
    np.testing.assert_allclose(out.E[0,iz],expected,rtol=1e-12)
    assert s.solve_info['reference_fields_used'] is False
    assert abs(s.power['closed_balance'])<1e-12


def test_uniform_relief_converges_to_raised_interface_phase_and_power():
    s=grid_vie.GridVIE(**kwargs(np.ones((8,8)),64))
    out=s.outgoing_substrate(0.)
    iz=np.flatnonzero((out.qx==0)&(out.qy==0))[0]
    expected=2/(1+s.ng)*np.exp(-1j*2*np.pi/405e-9*(s.ng-1)*150e-9)
    assert abs(out.E[0,iz]-expected)/abs(expected)<.001
    assert abs(s.power['closed_balance'])<.002


def test_circular_mask_rotation_rotates_input_independent_scattering():
    axis=(np.arange(12)+.5)*200e-9/12-100e-9
    mask=(np.hypot(axis[:,None],axis[None,:])<50e-9).astype(float)
    x=grid_vie.GridVIE(**kwargs(mask,16),polarization_axis='x')
    y=grid_vie.GridVIE(**kwargs(mask,16),polarization_axis='y')
    assert abs(x.power['T']-y.power['T'])<1e-8
    assert abs(x.power['R']-y.power['R'])<1e-8
    assert x.solve_info['relative_residual']<1e-6
