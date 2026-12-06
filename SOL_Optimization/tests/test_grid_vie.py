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


def test_recursive_and_dense_full_response_and_outgoing_fields_are_equivalent():
    rng=np.random.default_rng(6);mask=rng.uniform(size=(8,8))
    dense=grid_vie.GridVIE(**kwargs(mask,12),axial_kernel='dense')
    fast=grid_vie.GridVIE(**kwargs(mask,12),axial_kernel='recursive')
    p=rng.normal(size=dense.P.shape)+1j*rng.normal(size=dense.P.shape)
    np.testing.assert_allclose(fast._response(p),dense._response(p),rtol=3e-12,atol=3e-12)
    np.testing.assert_allclose(fast.tx,dense.tx,rtol=2e-7,atol=2e-9)
    assert fast.solve_info['axial_kernel_storage_bytes']<dense.solve_info['axial_kernel_storage_bytes']/10


def test_material_and_mirror_restrictions_preserve_same_grid_solution():
    axis=(np.arange(12)+.5)*200e-9/12-100e-9
    mask=(np.hypot(axis[:,None],axis[None,:])<50e-9).astype(float)
    full=grid_vie.GridVIE(**kwargs(mask,16),nyquist_policy='symmetric')
    restricted=grid_vie.GridVIE(**kwargs(mask,16),material_only=True,mirror=True,nyquist_policy='symmetric')
    np.testing.assert_allclose(restricted.P,full.P,rtol=2e-5,atol=2e-6)
    np.testing.assert_allclose(restricted.tx,full.tx,rtol=2e-6,atol=2e-8)
    assert restricted.solve_info['unknowns']<full.solve_info['unknowns']/4


def test_axial_reduced_model_reports_full_residual_separately():
    s=grid_vie.GridVIE(**kwargs(np.ones((8,8)),24),material_only=True,mirror=True,basis_size=4,nyquist_policy='symmetric')
    assert s.solve_info['axial_basis_size']==4
    assert s.solve_info['full_equation_relative_residual']>s.solve_info['relative_residual']


def test_material_only_restriction_preserves_legacy_discrete_solution():
    mask=np.zeros((8,8));mask[2:6,2:6]=1
    a=grid_vie.GridVIE(**kwargs(mask,12))
    b=grid_vie.GridVIE(**kwargs(mask,12),material_only=True)
    np.testing.assert_allclose(a.P,b.P,rtol=1e-5,atol=1e-6)


def test_symmetric_nyquist_operator_preserves_physical_mirror_subspace():
    from solopt.coupling.current_space import CurrentSpace
    mask=np.ones((8,8));s=grid_vie.GridVIE(**kwargs(mask,8),nyquist_policy='symmetric')
    c=CurrentSpace(mask,8,mirror=True);rng=np.random.default_rng(5)
    p=c.expand(rng.normal(size=c.size)+1j*rng.normal(size=c.size));v=s._response(p)
    np.testing.assert_allclose(v,c.expand(c.restrict(v)),atol=1e-13)


def test_column_block_preconditioner_keeps_same_reduced_equation_solution():
    mask=np.zeros((8,8));mask[2:6,2:6]=1
    options=dict(**kwargs(mask,16),material_only=True,mirror=True,basis_size=8,nyquist_policy='symmetric')
    a=grid_vie.GridVIE(**options,preconditioner='diagonal')
    b=grid_vie.GridVIE(**options,preconditioner='column')
    np.testing.assert_allclose(a.tx,b.tx,rtol=3e-6,atol=3e-8)
    assert b.solve_info['preconditioner']=='column'


def test_full_rank_complex_basis_is_only_a_coordinate_change():
    rng=np.random.default_rng(17);basis=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
    mask=np.zeros((8,8));mask[2:6,2:6]=1
    options=dict(**kwargs(mask,8),material_only=True,mirror=True,nyquist_policy='symmetric')
    a=grid_vie.GridVIE(**options)
    b=grid_vie.GridVIE(**options,axial_basis=basis)
    np.testing.assert_allclose(a.tx,b.tx,rtol=2e-6,atol=2e-8)
