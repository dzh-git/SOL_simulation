import numpy as np
import pytest
from solopt.coupling import current_validation
from solopt.coupling.rcwa1d import RCWA1D


def rcwa(pol='TE',pattern='111',nr=1.9):
    return RCWA1D(period_m=600e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.544217266837,relief_index=nr,
        cell_width_m=200e-9,pattern=pattern,polarization=pol,harmonics=41)


@pytest.mark.parametrize('pol',['TE','TM'])
def test_rcwa_axial_average_matches_independent_gauss_integration(pol):
    from scipy.special import roots_legendre
    s=rcwa(pol);edges=np.linspace(0,s.height_m,9)
    e,h=current_validation.rcwa_cell_averages(s,edges)
    nodes,weights=roots_legendre(24)
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        sampled=[s.order_fields((a+b)/2+(b-a)/2*v) for v in nodes]
        er=sum(w*v['E'] for w,v in zip(weights,sampled))/2
        hr=sum(w*v['H'] for w,v in zip(weights,sampled))/2
        np.testing.assert_allclose(e[:,:,i],er,atol=2e-12)
        np.testing.assert_allclose(h[:,:,i],hr,atol=2e-14)


def test_rectangular_material_projection_preserves_high_to_low_order_coupling():
    # Mask times order2 contributes to retained order0. Truncating E first
    # would remove the contribution and is not projection of the current.
    matrix=current_validation.interval_matrix(np.array([0]),np.array([-2,-1,0,1,2]),1.,[(0.,.25)])
    field=np.array([0,0,0,0,1.],complex)
    expected=.25*np.sinc(.5)*np.exp(-2j*np.pi*2*.125)
    assert (matrix@field)[0]==pytest.approx(expected)


@pytest.mark.parametrize('pol',['TE','TM'])
def test_region_currents_sum_to_full_and_empty_region_is_zero(pol):
    s=rcwa(pol,'010',nr=2.544217266837);target=np.arange(-10,11);edges=np.linspace(0,s.height_m,17)
    whole=current_validation.rcwa_projected_polarization(s,target,edges)
    left=current_validation.rcwa_projected_polarization(s,target,edges,(-300e-9,0.))
    right=current_validation.rcwa_projected_polarization(s,target,edges,(0.,300e-9))
    np.testing.assert_allclose(left+right,whole,atol=2e-12)
    absent=current_validation.rcwa_projected_polarization(s,target,edges,(200e-9,250e-9))
    np.testing.assert_allclose(absent,0.,atol=1e-13)


def test_weighted_complex_error_keeps_phase_and_fixed_scale():
    reference=np.array([[[1.+0j,2.+0j]]]);predicted=1j*reference
    result=current_validation.current_errors(predicted,reference,np.array([0.,1.,3.]),2.)
    assert result['relative_L2']==pytest.approx(np.sqrt(2))
    assert result['reference_RMS_over_fixed_scale']==pytest.approx(np.sqrt(3)/2)
    assert result['error_RMS_over_fixed_scale']==pytest.approx(np.sqrt(6)/2)


def test_fem_quadrature_projection_respects_physical_origin_and_cell_average():
    from scipy.special import roots_legendre
    x,w=roots_legendre(96);x=(x+1)*.125;w=w*.125
    z_edges=np.array([0.,.2,.5]);nodes,weights=roots_legendre(6)
    z=(z_edges[:-1,None]+z_edges[1:,None])/2+np.diff(z_edges)[:,None]*nodes/2
    wz=np.diff(z_edges)[:,None]*weights/2
    e=np.zeros((3,2,6,96),complex);e[1]=(1+2j)*(1+z[:,:,None])
    f={'x_quad_m':x,'weights_x_m':w,'z_edges_m':z_edges,'z_quad_m':z,
       'weights_z_m':wz,'COMSOL_E':e}
    orders=np.array([-1,0,1])
    p=current_validation.project_fem_polarization(f,orders,1.,3.)
    mask=current_validation.interval_matrix(orders,np.array([0]),1.,[(0.,.25)])[:,0]
    expected=3*mask[:,None]*(1+2j)*(1+(z_edges[:-1]+z_edges[1:])/2)
    np.testing.assert_allclose(p[1],expected,atol=2e-13)
    np.testing.assert_allclose(p[[0,2]],0.)


@pytest.mark.parametrize('pol',['TE','TM'])
def test_vie_regional_sum_reconstructs_saved_current_without_masking_it_twice(pol):
    from solopt.coupling.self_consistent import SelfConsistentStrip
    args=dict(period_m=600e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.544217266837,relief_index=2.544217266837,
        cell_width_m=100e-9,pattern='010',polarization=pol,harmonics=21,z_cells=32)
    s=SelfConsistentStrip(**args)
    task={'pattern':'010','config':{'physics':{'ring_n':s.nr,'incident_n':s.na},
        'geometry':{'cell_width_nm':100.},'comsol':{'supercell_cells':3,'guard_nm':150.}}}
    data={'orders':s.orders,'internal_E_coefficients':s.internal_E_coefficients,
          'polarization_coefficients':s.polarization_coefficients}
    full=current_validation.vie_region_polarization(task,data)
    left=current_validation.vie_region_polarization(task,data,(-300e-9,0.))
    right=current_validation.vie_region_polarization(task,data,(0.,300e-9))
    np.testing.assert_allclose(full,left+right,atol=2e-13)
    saved=current_validation.physical_polarization(s.polarization_coefficients)
    assert np.linalg.norm(full-saved)/np.linalg.norm(saved)<1e-7


def test_unfiltered_material_gram_norm_matches_real_space_quadrature():
    from scipy.special import roots_legendre
    rng=np.random.default_rng(17);orders=np.arange(-3,4);edges=np.array([0.,.2,.5])
    a=rng.normal(size=(3,7,2))+1j*rng.normal(size=(3,7,2));b=.8j*a
    segments=[(-.31,-.07),(.11,.23)]
    result=current_validation.material_current_errors(a,orders,b,orders,1.,segments,edges,2.)
    nodes,weights=roots_legendre(96);aa=bb=dd=0.
    for left,right in segments:
        x=(left+right)/2+(right-left)/2*nodes;wx=(right-left)/2*weights
        basis=np.exp(-2j*np.pi*orders[:,None]*x)
        ar=np.einsum('cmz,mx->czx',a,basis);br=np.einsum('cmz,mx->czx',b,basis)
        wz=np.diff(edges)/(edges[-1]-edges[0])
        bb+=np.sum(abs(br)**2*wz[None,:,None]*wx)
        dd+=np.sum(abs(ar-br)**2*wz[None,:,None]*wx)
    assert result['relative_L2']==pytest.approx(np.sqrt(dd/bb),rel=1e-12)
    assert result['error_RMS_over_fixed_scale']==pytest.approx(np.sqrt(dd)/2,rel=1e-12)


def test_saved_current_identity_gate_rejects_inconsistent_internal_fields():
    from tools.check_internal_currents import require_current_identity
    edges=np.array([0.,1.,2.]);saved=np.ones((3,3,2),complex)
    assert require_current_identity(saved,saved,edges,1.,1e-9)['relative_L2']==0.
    with pytest.raises(ValueError,match='identity'):
        require_current_identity(saved*.99,saved,edges,1.,1e-9)


def test_vie_te_implied_cell_average_fields_match_uniform_layer_reference():
    from solopt.coupling.self_consistent import SelfConsistentStrip
    args=dict(period_m=600e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.544217266837,relief_index=1.9,
        cell_width_m=200e-9,pattern='111',polarization='TE',harmonics=11)
    s=SelfConsistentStrip(**args,z_cells=128);ref=RCWA1D(**args)
    edges=np.linspace(0,s.height_m,129)
    e,h=current_validation.vie_te_implied_cell_fields(s,edges)
    er,hr=current_validation.rcwa_cell_averages(ref,edges)
    assert np.linalg.norm(e-er)/np.linalg.norm(er)<.001
    assert np.linalg.norm(h-hr)/np.linalg.norm(hr)<.001


def test_current_verdict_does_not_upgrade_bandlimited_pass_to_full_current():
    from tools.check_internal_currents import current_verdict
    result=current_verdict([.0045,.0051],[.00054],[.0100054,.0088],[.003718,.004079])
    assert result['bandlimited_current_working_target_passed']
    assert not result['unfiltered_current_target_passed']
    assert not result['unfiltered_reference_working_budget_passed']
    assert not result['internal_current_working_target_passed']
    assert not current_verdict([],[],[],[])['internal_current_working_target_passed']
