import numpy as np
import pytest
from solopt.coupling.grid_vie import GridVIE
from solopt.coupling.current_space import CurrentSpace


def options():
    a=np.zeros((8,8));a[2:6,2:6]=1.;a[1,3:5]=a[6,3:5]=.25;a[3:5,1]=a[3:5,6]=.25
    return dict(period_m=200e-9,wavelength_m=405e-9,height_m=150e-9,incident_index=1.,
        substrate_index=2.544217266837,relief_index=2.544217266837,material_fraction=a,z_cells=12,
        material_only=True,mirror=True,basis_size=4,nyquist_policy='symmetric',relative_tolerance=1e-8)


@pytest.mark.parametrize('complex_basis',[False,True])
@pytest.mark.parametrize('policy',['legacy','symmetric'])
@pytest.mark.parametrize('pre',['diagonal','column'])
@pytest.mark.parametrize('polarization',['x','y'])
def test_projected_end_to_end_matches_expanded_operator_residual_and_radiation(complex_basis,policy,pre,polarization):
    kw=options();kw.update(nyquist_policy=policy,mirror=policy=='symmetric',preconditioner=pre,polarization_axis=polarization)
    rng=np.random.default_rng(321)
    if complex_basis:kw['axial_basis']=rng.normal(size=(12,4))+1j*rng.normal(size=(12,4))
    old=GridVIE(**kw);new=GridVIE(**kw,execution='projected',frequency_block=7)
    v=rng.normal(size=new.space.size)+1j*rng.normal(size=new.space.size)
    want=old.space.restrict(old._response(old.space.expand(v)))
    got=new.space.restrict_coefficients(new._coefficient_response(new.space.expand_coefficients(v)))
    np.testing.assert_allclose(got,want,rtol=2e-12,atol=2e-12)
    for name in('tx','ty','rx','ry'):np.testing.assert_allclose(getattr(new,name),getattr(old,name),rtol=2e-7,atol=2e-9)
    assert abs(new.solve_info['full_equation_relative_residual']-old.solve_info['full_equation_relative_residual'])<2e-8
    assert new.projected.axial.b.size<new.n*new.n/2
    assert abs(new.power['closed_balance']-old.power['closed_balance'])<1e-9


def test_projected_solve_and_export_never_expand_full_axial_current(monkeypatch):
    def fail(*a,**k):pytest.fail('Full physical current/response reached in projected execution')
    monkeypatch.setattr(CurrentSpace,'expand',fail)
    monkeypatch.setattr(GridVIE,'_response',fail)
    s=GridVIE(**options(),execution='projected')
    e=s.outgoing_substrate(100e-9)
    assert s.coefficients.size==s.space.size
    assert not hasattr(s,'P')
    assert np.isfinite(e.E).all() and s.solve_info['converged']
    assert s.solve_info['full_equation_relative_residual']>s.solve_info['relative_residual']


def test_projected_zero_code_keeps_exact_substrate():
    kw=options();kw['material_fraction']=np.zeros((8,8))
    s=GridVIE(**kw,execution='projected')
    assert s.coefficients.size==0
    assert abs(s.power['closed_balance'])<1e-12
