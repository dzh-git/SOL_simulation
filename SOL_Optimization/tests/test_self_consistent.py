import sys
import numpy as np
import pytest
from solopt.coupling import self_consistent


def make_solver(pattern='000',pol='TE',**kw):
    args=dict(period_m=600e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.544217266837,relief_index=2.544217266837,
        cell_width_m=200e-9,pattern=pattern,polarization=pol,harmonics=21,z_cells=32,
        relative_tolerance=1e-9)
    args.update(kw)
    return self_consistent.SelfConsistentStrip(**args)


def test_te_blank_interface_has_zero_current_and_fresnel_six_fields():
    s=make_solver();x=np.linspace(-250e-9,250e-9,17);z=-100e-9
    e,h=s.fields(x,z)
    expected=2/(1+s.ng)*np.exp(1j*s.k0*s.ng*z)
    np.testing.assert_allclose(e[1],expected,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(h[0],s.ng/s.Z0*expected,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(e[[0,2]],0.,atol=1e-12)
    np.testing.assert_allclose(s.polarization_coefficients,0.,atol=1e-12)
    assert s.power['R']==pytest.approx(((1-s.ng)/(1+s.ng))**2,rel=1e-10)
    assert abs(s.power['closed_balance'])<1e-10


def test_te_uniform_layer_matches_analytic_fabry_perot_phase_and_power():
    s=make_solver('111',harmonics=11,z_cells=64)
    nr,ng,ka=s.nr,s.ng,s.k0
    r01=(1-nr)/(1+nr);r12=(nr-ng)/(nr+ng)
    t=2/(1+nr)*2*nr/(nr+ng)*np.exp(1j*ka*s.height_m)*np.exp(-1j*ka*nr*s.height_m)/(1+r01*r12*np.exp(-2j*ka*nr*s.height_m))
    e,h=s.fields(np.array([0.]),-100e-9)
    assert abs(e[1,0]-t*np.exp(-1j*ka*ng*100e-9))/abs(t)<.002
    assert abs(s.power['closed_balance'])<.002


def test_te_actual_scattering_is_solved_without_a_reference_field():
    s=make_solver('010',cell_width_m=100e-9,harmonics=41,z_cells=64)
    assert np.linalg.norm(s.polarization_coefficients)>0
    assert s.solve_info['relative_residual']<1e-8
    assert s.solve_info['converged']
    assert not s.solve_info['reference_fields_used']
    assert s.power['R']>=0 and s.power['T']>0
    assert abs(s.power['closed_balance'])<.003


def test_prototype_rejects_unbounded_or_unsupported_inputs():
    with pytest.raises(ValueError):make_solver(harmonics=323)
    with pytest.raises(ValueError):make_solver(z_cells=129)
    with pytest.raises(ValueError):make_solver(substrate_index=2.-.01j)


def test_tm_blank_interface_recovers_negative_hy_and_zero_current():
    s=make_solver(pol='TM');z=-100e-9
    e,h=s.fields(np.array([0.,20e-9]),z)
    expected=2/(1+s.ng)*np.exp(1j*s.k0*s.ng*z)
    np.testing.assert_allclose(e[0],expected,rtol=1e-10)
    np.testing.assert_allclose(h[1],-s.ng/s.Z0*expected,rtol=1e-10)
    np.testing.assert_allclose(s.polarization_coefficients,0.,atol=1e-12)


def test_tm_uniform_slab_has_correct_fabry_perot_phase_and_energy():
    s=make_solver('111',pol='TM',harmonics=11,z_cells=64,relief_index=1.9)
    nr,ng,k=s.nr,s.ng,s.k0
    r01=(1-nr)/(1+nr);r12=(nr-ng)/(nr+ng)
    t=2/(1+nr)*2*nr/(nr+ng)*np.exp(1j*k*s.height_m)*np.exp(-1j*k*nr*s.height_m)/(1+r01*r12*np.exp(-2j*k*nr*s.height_m))
    e,h=s.fields(np.array([0.]),-100e-9)
    assert abs(e[0,0]-t*np.exp(-1j*k*ng*100e-9))/abs(t)<.002
    assert abs(s.power['closed_balance'])<.002


def test_tm_nonzero_coupled_currents_match_an_independent_modal_reference():
    from solopt.coupling.rcwa1d import RCWA1D
    args=dict(period_m=600e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.544217266837,relief_index=2.544217266837,
        cell_width_m=100e-9,pattern='010',polarization='TM',harmonics=41)
    s=self_consistent.SelfConsistentStrip(**args,z_cells=64)
    ref=RCWA1D(**args)
    x=np.linspace(-290e-9,290e-9,64)
    e,h=s.fields(x,-100e-9);er,hr=ref.fields(x,-100e-9)
    assert np.linalg.norm(e-er)/np.linalg.norm(er)<.003
    assert np.linalg.norm(h-hr)/np.linalg.norm(hr)<.003
    assert np.linalg.norm(s.polarization_coefficients[0])>0
    assert np.linalg.norm(s.polarization_coefficients[1])>0


@pytest.mark.parametrize('pol',['TE','TM'])
def test_input_only_solver_runs_with_reference_module_unavailable(monkeypatch,pol):
    monkeypatch.setitem(sys.modules,'solopt.coupling.rcwa1d',None)
    s=make_solver('010',pol=pol,harmonics=11,z_cells=16)
    assert s.solve_info['converged']
    assert s.solve_info['reference_fields_used'] is False


@pytest.mark.parametrize('pol',['TE','TM'])
def test_arbitrary_incident_medium_and_complex_amplitude_keep_global_phase(pol):
    amp=.4+.7j;s=make_solver(pol=pol,incident_index=1.2,amplitude=amp)
    x=np.array([0.]);z=225e-9;e,h=s.fields(x,z)
    down=amp*np.exp(1j*s.k0*s.na*z)
    up=(s.na-s.ng)/(s.na+s.ng)*amp*np.exp(-1j*s.k0*s.na*z)
    ei=1 if pol=='TE' else 0;hi=0 if pol=='TE' else 1
    assert e[ei,0]==pytest.approx(down+up,rel=1e-10,abs=1e-12)
    assert h[hi,0]==pytest.approx((1 if pol=='TE' else -1)*s.na/s.Z0*(down-up),rel=1e-10,abs=1e-12)


def test_prototype_acceptance_requires_resolved_reference_and_complete_metrics():
    from tools.check_self_consistent import stage_acceptance
    good=[{'E_relative_L2':.002,'H_relative_L2':.002,'nonzero_E_relative_L2':.003,'nonzero_H_relative_L2':.003}]
    reference=[{k:1e-4 for k in good[0]}]
    assert stage_acceptance(good,{'R':1e-4,'T':-1e-4},1e-5,reference)['passed']
    bad_ref=[dict(reference[0],nonzero_H_relative_L2=.002)]
    assert not stage_acceptance(good,{'R':0.,'T':0.},0.,bad_ref)['passed']
    assert not stage_acceptance([dict(good[0],H_relative_L2=None)],{'R':0.,'T':0.},0.,reference)['passed']


def test_source_checkout_input_template_is_sufficient_without_archived_solver_jobs():
    import json
    from pathlib import Path
    task=json.loads(Path('configs/self_consistent_strip_task.json').read_text(encoding='utf8'))
    s=self_consistent.SelfConsistentStrip.from_task(task,'TE',harmonics=11,z_cells=16)
    assert s.period_m==pytest.approx(2.3e-6)
    assert s.height_m==pytest.approx(150e-9)
    e,h=s.fields(np.array([0.,100e-9]),-100e-9)
    assert np.isfinite(e).all() and np.isfinite(h).all()
    assert s.solve_info['reference_fields_used'] is False
