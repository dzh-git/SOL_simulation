import numpy as np
import pytest
from scipy.constants import c,mu_0

from solopt.propagation import observables as obs


def plane_pair(qx=0.,qy=0.,et=(1.,0.),n=2.,wavelength=1.):
    k=2*np.pi*n/wavelength;b=np.sqrt(k*k-qx*qx-qy*qy)
    e=np.array([*et,(qx*et[0]+qy*et[1])/b],complex)
    h=np.cross(np.array([qx,qy,-b]),e)/(2*np.pi*c/wavelength*mu_0)
    return e[:,None],h[:,None],b


def test_oblique_two_axis_mode_has_physical_vector_phase_and_flux():
    e,h,b=plane_pair(2.,3.,(1.,.3j))
    s=obs.DownwardOrders.from_components([2.],[3.],e,h,1.,1.,2.,.1)
    x=np.array([.05,.2]);y=np.array([-.15,.1])
    ee,hh=s.fields_at(.7,x,y)
    phase=np.exp(-1j*(2*x[None,:]+3*y[:,None]+b*.6))
    np.testing.assert_allclose(ee,e[:,:,None]*phase,atol=1e-14)
    np.testing.assert_allclose(hh,h[:,:,None]*phase,atol=1e-16)
    assert s.power_W()==pytest.approx(float(-.5*np.real(np.cross(e[:,0],h[:,0].conj())[2])))


def test_source_depth_is_subtracted_and_backward_not_allowed():
    e,h,b=plane_pair()
    s=obs.DownwardOrders.from_components([0.],[0.],e,h,1.,1.,2.,.1)
    ee,_=s.fields_at(.1,[0.],[0.])
    np.testing.assert_allclose(ee[:,0,0],e[:,0])
    with pytest.raises(ValueError,match='depth'):s.fields_at(.05,[0.],[0.])


def test_evanescent_only_spectrum_cannot_be_reported_as_valid_output():
    e=np.array([[1.],[0.],[0.]],complex);h=e.copy()
    with pytest.raises(ValueError,match='propagating'):
        obs.DownwardOrders.from_components([20.],[0.],e,h,1.,1.,2.,.1)


def test_one_shared_global_phase_is_allowed_but_relative_order_phase_changes_image():
    e0,h0,_=plane_pair();e1,h1,_=plane_pair(2.,0.)
    e=np.concatenate([e0,e1],axis=1);h=np.concatenate([h0,h1],axis=1)
    phase=np.exp(.8j)
    exact=obs.complex_field_error(phase*e,phase*h,e,h)
    assert exact['shared_phase_aligned_relative_L2']<1e-14
    assert exact['raw_relative_L2']>.5
    changed=obs.complex_field_error(e*np.array([1.,phase]),h*np.array([1.,phase]),e,h)
    assert changed['shared_phase_aligned_relative_L2']>.1


def test_image_error_and_absolute_efficiency_use_fixed_incident_power():
    x=(np.arange(64)+.5)/64-.5
    e,h,_=plane_pair();e=np.broadcast_to(e[:,:,None],(3,64,64));h=np.broadcast_to(h[:,:,None],e.shape)
    r=obs.compare_outputs(e*1.1,h*1.1,e,h,x,x,[.1,.2],2.)
    assert r['power_density_relative_L2']==pytest.approx(.21)
    assert r['eta_absolute_errors'][0]==pytest.approx(.21*r['reference_disks']['eta'][0])
    assert not r['image_engineering_target_passed']
    with pytest.raises(ValueError,match='reference'):obs.compare_outputs(e,h,e*0,h*0,x,x,[.1],2.)


def test_rank_certifies_only_disjoint_known_error_intervals():
    records=[{'name':'A','eta':.0012,'error_bound':.00011},
             {'name':'B','eta':.0014,'error_bound':.00010}]
    assert not obs.rank_candidates(records)['adjacent_comparisons'][0]['order_certified']
    records[0]['error_bound']=.00002;records[1]['error_bound']=.00003
    assert obs.rank_candidates(records)['adjacent_comparisons'][0]['order_certified']
    records[0]['error_bound']=None
    assert not obs.rank_candidates(records)['adjacent_comparisons'][0]['order_certified']


def test_nonzero_orders_reuse_full_field_phase_instead_of_refitting_zero_relative_phase():
    e0,h0,_=plane_pair();e1,h1,_=plane_pair(2.,0.)
    er=np.concatenate([10*e0,e1],axis=1);hr=np.concatenate([10*h0,h1],axis=1)
    e=er*np.array([1.,np.exp(.8j)]);h=hr*np.array([1.,np.exp(.8j)])
    full=obs.complex_field_error(e,h,er,hr)
    phase=complex(*full['shared_phase_real_imag'])
    nonzero=obs.complex_field_error(e[:,1:],h[:,1:],er[:,1:],hr[:,1:],shared_phase=phase)
    assert nonzero['shared_phase_aligned_relative_L2']>.7
    assert nonzero['shared_phase_real_imag']==full['shared_phase_real_imag']
