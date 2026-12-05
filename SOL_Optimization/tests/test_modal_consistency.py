import numpy as np
import pytest
from scipy.constants import c, mu_0

from solopt.propagation import modal_consistency as consistency
from solopt.propagation.diagnostics import modal_plane


def tm_wave(order=(3, -2), upward=False, period=600e-9, n=32):
    axis=(np.arange(n)+.5)*period/n-period/2
    qx,qy=2*np.pi*np.asarray(order)/period
    q=np.hypot(qx,qy);k=2*np.pi/405e-9
    beta=np.sqrt(k*k-q*q+0j)
    if beta.imag>0: beta=-beta
    sign=1 if upward else -1
    e=np.array([qx/q,qy/q,-sign*q/beta],complex)*(.3+.2j)
    h=np.cross([qx,qy,sign*beta],e)/(2*np.pi*c/405e-9*mu_0)
    phase=np.exp(-1j*(qx*axis[None,:]+qy*axis[:,None]))
    return e[:,None,None]*phase,h[:,None,None]*phase,beta


@pytest.mark.parametrize('order', [(1,0),(3,-2)])
def test_e_only_tm_recovers_both_directions_including_oblique_evanescence(order):
    e,h,_=tm_wave(order)
    eu,hu,_=tm_wave(order,upward=True)
    m=modal_plane(e+.21j*eu,h+.21j*hu,600e-9,405e-9,1.)
    split=consistency.tm_electric_split(m)
    np.testing.assert_allclose(split['down_E'],m.down_E,atol=1e-13)
    np.testing.assert_allclose(split['up_E'],m.up_E,atol=1e-13)


def test_tm_e_only_does_not_turn_h_only_noise_into_an_incoming_wave():
    e,h,_=tm_wave((3,0),upward=True)
    original=modal_plane(e,h,600e-9,405e-9,1.)
    perturbed=modal_plane(e,h*1.01,600e-9,405e-9,1.)
    split=consistency.tm_electric_split(perturbed)
    np.testing.assert_allclose(split['down_E'],0.,atol=1e-13)
    assert np.linalg.norm(perturbed.down_E)>1e-3
    np.testing.assert_allclose(split['up_E'],original.up_E,atol=1e-13)


def test_tm_e_only_excludes_zero_and_te_without_claiming_full_source_acceptance():
    e=np.zeros((3,8,8),complex);e[1]=1.
    h=np.zeros_like(e);h[0]=1/(mu_0*c)
    split=consistency.tm_electric_split(modal_plane(e,h,600e-9,405e-9,1.))
    np.testing.assert_allclose(split['down_E'],0.)
    assert not split['eligible'][0,0]


@pytest.mark.parametrize('direction', ['down','up'])
def test_multi_plane_prediction_uses_only_decaying_factors(direction):
    z=np.array([225.,275.,350.])*1e-9
    beta=np.array([2*np.pi/405e-9,-1j*1e10])
    source=2 if direction=='down' else 0
    sign=1 if direction=='down' else -1
    expected=(np.array([.2+.1j,.03])[None,:]*
              np.exp(sign*1j*(z-z[source])[:,None]*beta))
    result=consistency.stable_plane_prediction(expected,beta,z,direction)
    assert result['source_index']==source
    np.testing.assert_allclose(result['predicted'],expected)
    np.testing.assert_allclose(result['residual'],0.,atol=1e-15)
    corrupted=expected.copy();corrupted[1,1]=.001
    result=consistency.stable_plane_prediction(corrupted,beta,z,direction)
    assert abs(result['residual'][1,1])==pytest.approx(.001)


def test_multi_plane_prediction_rejects_wrong_axes_and_active_branch():
    with pytest.raises(ValueError):
        consistency.stable_plane_prediction(np.ones((3,2)),np.ones(2),[1.,1.,2.],'down')
    with pytest.raises(ValueError):
        consistency.stable_plane_prediction(np.ones((3,2)),[1.,1j],[1.,2.,3.],'down')


def test_native_comparison_uses_actual_extruded_width_not_radial_period(tmp_path):
    import json
    from tools.check_modal_consistency import native_check
    from solopt.propagation.diagnostics import direct_orders
    e,h,_=tm_wave((1,0),upward=True,period=200e-9,n=8)
    f=np.concatenate([e,h]);orders=[[0,0],[1,0]];zs=[225.,275.,350.]
    strip=tmp_path/'strip';case=strip/'case_0';case.mkdir(parents=True)
    native=tmp_path/'native';native.mkdir();out=tmp_path/'out';out.mkdir()
    # extruded width comes from strip extent plus guards, not radial period.
    cfg={'geometry':{'period_um':.9},'physics':{'wavelength_nm':405.,'incident_n':1.,'amplitude_V_per_m':1.}}
    report={'source_task':{'config':cfg},'source_model_sha256':'analytic_fixture','mesh':{'width_m':200e-9}}
    (case/'diagnostics.json').write_text(json.dumps(report))
    np.savez_compressed(case/'planes_n128.npz',air_z_nm=zs,air_fields=[f]*3,
        metadata_json=json.dumps({'source_model_sha256':'analytic_fixture'}))
    np.savez_compressed(native/'projection.npz',orders=orders,plane_z_nm=zs,
        integration_order=[24]*3,coefficients=[direct_orders(f,200e-9,orders)]*3,
        metadata_json=json.dumps({'source_model_sha256':'analytic_fixture'}))
    (native/'request.json').write_text(json.dumps({'source_task':{'config':cfg}}))
    (native/'model_integrity.json').write_text(json.dumps({'unchanged':True}))
    result=native_check(native,strip,out,[])
    assert max(r['selected_nonzero_EH_down_vector_over_E0'] for r in result['rows'])<1e-12


def test_native_projection_request_records_mesh_width_without_starting_comsol(tmp_path,monkeypatch):
    import json
    import sys
    from tools import project_saved_modes as tool
    source=tmp_path/'source';source.mkdir();out=tmp_path/'out';out.mkdir()
    task={'config':{'comsol':{'substrate_depth_nm':250.,'air_height_nm':250.},
                    'geometry':{'ring_height_nm':150.,'period_um':.25}}}
    (source/'task.json').write_text(json.dumps(task))
    (source/'mesh_info.json').write_text(json.dumps({'dimension':3,'width_m':200e-9}))
    (source/'solved_TM.mph').write_bytes(b'analytic test fixture; never passed to COMSOL')
    monkeypatch.setattr(tool,'new_run',lambda *args:out)
    class CompletedWorker:
        returncode=0
        def poll(self):return 0
        def wait(self):return 0
    monkeypatch.setattr(tool.subprocess,'Popen',lambda *args,**kwargs:CompletedWorker())
    monkeypatch.setattr(sys,'argv',['project_saved_modes.py','--source-job',str(source)])
    tool.main()
    request=json.loads((out/'request.json').read_text())
    assert request['source_width_m']==pytest.approx(200e-9)
    assert request['new_solves']==0
