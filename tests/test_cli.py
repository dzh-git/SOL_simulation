import subprocess
import sys
import importlib
import json


def test_cli_exposes_all_independent_stages():
    assert importlib.util.find_spec('main') is not None
    result=subprocess.run([sys.executable,'main.py','--help'],capture_output=True,text=True)
    assert result.returncode==0
    for name in ['check','build','solve','export','propagate','analyze','validate','all']:
        assert name in result.stdout


def test_stage_propagate_refuses_missing_nearfield(tmp_path):
    assert importlib.util.find_spec('main') is not None
    result=subprocess.run([sys.executable,'main.py','--stage','propagate','--run-dir',str(tmp_path)],capture_output=True,text=True)
    assert result.returncode!=0
    assert not (tmp_path/'metrics.json').exists()


def test_postprocess_override_persists_for_following_stages(tmp_path):
    from main import resolve_run_config
    from configuration import load_config,write_json
    import copy
    cfg=load_config('config.json'); write_json(tmp_path/'config_snapshot.json',cfg)
    changed=copy.deepcopy(cfg); changed['propagation']['signal_radius_nm']=220.
    path=tmp_path/'alternative.json'; write_json(path,changed)
    resolve_run_config(tmp_path,path)
    resolved=resolve_run_config(tmp_path,None)
    assert resolved['propagation']['signal_radius_nm']==220.
    assert json.loads((tmp_path/'config_snapshot.json').read_text())==cfg


def test_validation_resume_rejects_stale_export_configuration(tmp_path):
    from validation import prepare_case_directory
    from configuration import load_config,write_json
    import copy
    import pytest
    cfg=load_config('config.json'); write_json(tmp_path/'config_snapshot.json',cfg)
    (tmp_path/'near_field.npz').write_bytes(b'UNIT_TEST_SENTINEL_NOT_SOLVER_DATA')
    changed=copy.deepcopy(cfg); changed['simulation']['extraction_z_nm']+=10
    with pytest.raises(ValueError,match='mismatch'):
        prepare_case_directory(tmp_path,changed)
    assert json.loads((tmp_path/'config_snapshot.json').read_text())==cfg


def test_validation_can_reprocess_same_physics_without_relabeling_source(tmp_path):
    from validation import prepare_case_directory
    from configuration import load_config,write_json
    import copy
    cfg=load_config('config.json'); write_json(tmp_path/'config_snapshot.json',cfg)
    changed=copy.deepcopy(cfg); changed['propagation']['zero_padding_factor']+=1
    prepare_case_directory(tmp_path,changed)
    assert json.loads((tmp_path/'config_snapshot.json').read_text())==cfg
    assert json.loads((tmp_path/'postprocess_config.json').read_text())==changed


def test_observation_resume_checks_actual_export_not_original_snapshot(tmp_path):
    from validation import observation_exports_match
    from configuration import load_config,write_json
    import numpy as np
    cfg=load_config('config.json'); write_json(tmp_path/'config_snapshot.json',cfg)
    for m in (1,-1):
        np.savez(tmp_path/f'mode_{m:+d}.npz',observation_z_m=np.array([500.,700.,900.])*1e-9)
    assert not observation_exports_match(tmp_path,cfg)
    for m in (1,-1):
        np.savez(tmp_path/f'mode_{m:+d}.npz',observation_z_m=np.array(cfg['validation']['observation_z_nm'])*1e-9)
    assert observation_exports_match(tmp_path,cfg)
