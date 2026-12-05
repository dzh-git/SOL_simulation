"""Physical equivalence and single-variable diagnostics, without starting FEM."""
import numpy as np
import pytest


def cfg():
    from solopt.configuration import load_config
    c=load_config('configs/nonzero3d_patterned_control.json')
    c['comsol'].update(supercell_cells=3,guard_nm=25.,field_order=2)
    c['locality']['reference_cells']=3
    return c


def test_extruded_geometry_matches_centered_planar_strip():
    from solopt.comsol_backend.dimensional import extrusion_plan
    plan=extrusion_plan(cfg(),'010')
    assert plan['width_m']==pytest.approx(200e-9)
    np.testing.assert_allclose(plan['segments_m'],[(-25e-9,25e-9)],rtol=1e-12,atol=1e-20)
    assert plan['invariant_axis']=='y'
    assert plan['production_authorized'] is False


def test_extrusion_rejects_oversized_or_uniform_mesh_shortcut():
    from solopt.comsol_backend.dimensional import extrusion_plan
    c=cfg();c['comsol']['reference3d_mesh']='uniform_swept'
    with pytest.raises(ValueError,match='standard'):extrusion_plan(c,'010')
    c=cfg();c['comsol']['guard_nm']=1000
    with pytest.raises(ValueError,match='0.3'):extrusion_plan(c,'010')


def test_extrusion_requires_ports_because_pml_is_not_meshed():
    from solopt.comsol_backend.dimensional import extrusion_plan
    c=cfg();c['comsol']['reference3d_excitation']='scattered_legacy'
    with pytest.raises(ValueError,match='periodic_ports'):extrusion_plan(c,'010')


def test_pair_cannot_call_full_cover_and_patterned_strip_equivalent():
    from solopt.comsol_backend.dimensional import comparable_pair
    a={'config':cfg(),'kind':'planar','pattern':'010','uniform':True}
    b={**a,'kind':'extruded3d','uniform':False}
    with pytest.raises(ValueError,match='uniform'):comparable_pair(a,b,200e-9,200e-9)


def test_depth_pairs_preserve_separation_and_stay_inside():
    from solopt.comsol_backend.dimensional import depth_pairs_nm
    assert depth_pairs_nm(250)==[(100.,175.)]
    assert depth_pairs_nm(500)==[(100.,175.),(200.,275.),(300.,375.),(400.,475.)]
    with pytest.raises(ValueError):depth_pairs_nm(175)


def test_compare_complex_fields_does_not_fit_phase_or_amplitude():
    from solopt.comsol_backend.dimensional import compare_fields
    ref=np.ones((6,3,3),complex);got=ref*np.exp(.01j)
    r=compare_fields(got,ref)
    assert r['E_relative_L2']==pytest.approx(abs(np.exp(.01j)-1))
    assert not r['passed']
