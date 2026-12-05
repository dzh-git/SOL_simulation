from copy import deepcopy
import pytest
from solopt.configuration import load_config,normalized,response_signature,validation_signature


def test_excitation_is_explicit_and_changes_3d_validation_not_planar_library():
    legacy=load_config('configs/local_validation.json')
    legacy['comsol']['reference3d_excitation']='scattered_legacy'
    repaired=deepcopy(legacy);repaired['comsol']['reference3d_excitation']='periodic_ports'
    normalized(repaired)
    assert response_signature(legacy)==response_signature(repaired)
    assert validation_signature(legacy)!=validation_signature(repaired)
    invalid=deepcopy(legacy);invalid['comsol']['reference3d_excitation']='unknown'
    with pytest.raises(ValueError,match='reference3d_excitation'):normalized(invalid)


def test_legacy_normalization_does_not_rewrite_saved_snapshot():
    legacy=load_config('configs/local_validation.json');legacy['comsol'].pop('reference3d_excitation',None)
    assert 'reference3d_excitation' not in normalized(legacy)['comsol']


def test_uniform_mesh_is_explicit_and_port_budget_is_positive():
    cfg=load_config('configs/local_validation.json')
    cfg['comsol']['reference3d_mesh']='uniform_swept'
    cfg['comsol']['reference3d_max_port_modes']=121
    normalized(cfg)
    cfg['comsol']['reference3d_max_port_modes']=0
    with pytest.raises(ValueError,match='reference3d_max_port_modes'):normalized(cfg)


def test_out_of_core_storage_preserves_physical_response_identity():
    cfg=load_config('configs/local_validation.json');changed=deepcopy(cfg)
    changed['comsol']['out_of_core']='on';changed['comsol']['solver_memory_mb']=512.
    normalized(changed)
    assert response_signature(cfg)==response_signature(changed)
    changed['comsol']['out_of_core']='invalid'
    with pytest.raises(ValueError,match='out_of_core'):normalized(changed)


def test_new_default_uses_repaired_ports_and_legacy_file_keeps_original_excitation(tmp_path):
    import json
    from solopt.configuration import default_config
    assert default_config()['comsol']['reference3d_excitation']=='periodic_ports'
    cfg=load_config('configs/local_validation.json');cfg['comsol'].pop('reference3d_excitation')
    p=tmp_path/'legacy.json';p.write_text(json.dumps(cfg))
    assert load_config(p)['comsol']['reference3d_excitation']=='scattered_legacy'
