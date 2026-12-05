import importlib.util
from pathlib import Path
import pytest


def test_destination_budget_preserves_real_free_ram_and_rejects_insufficient_ram():
    path=Path(__file__).parents[1]/'tools/agent_preflight.py'
    spec=importlib.util.spec_from_file_location('agent_preflight',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for available in (2.,6.5,32.,128.):
        resources=module.propose_resources(available,8)
        assert resources['max_worker_rss_gb']+resources['reserve_ram_gb'] <= available
        assert resources['max_worker_rss_gb'] <= 32
        assert resources['reserve_ram_gb'] >= 1
    with pytest.raises(MemoryError):
        module.propose_resources(1.5,8)


def test_single_case_helper_rejects_production_size_before_starting_solver():
    import sys
    from solopt.configuration import load_config
    path=Path(__file__).parents[1]/'tools/run_small_comsol_case.py'
    spec=importlib.util.spec_from_file_location('small_case',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cfg=load_config(Path(__file__).parents[1]/'configs/production.json')
    with pytest.raises(ValueError,match='validation-size'):
        module.validate_case(cfg,'periodic3d','1')


def test_preflight_configuration_generation_preserves_physics(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    import psutil
    path=Path(__file__).parents[1]/'tools/agent_preflight.py'
    spec=importlib.util.spec_from_file_location('agent_prepare',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    (tmp_path/'configs').mkdir()
    original=json.loads((Path(__file__).parents[1]/'configs/production.json').read_text(encoding='utf-8'))
    (tmp_path/'configs/production.json').write_text(json.dumps(original),encoding='utf-8')
    monkeypatch.setattr(module,'__file__',str(tmp_path/'tools/agent_preflight.py'))
    monkeypatch.setattr(psutil,'virtual_memory',lambda:SimpleNamespace(total=16e9,available=8e9))
    assert module.main(['--prepare-config'])==0
    created=list((tmp_path/'configs').glob('destination_*.json'))
    assert len(created)==1
    actual=json.loads(created[0].read_text())
    assert actual['physics']==original['physics']
    assert actual['geometry']==original['geometry']
    assert actual['resources']['max_worker_rss_gb']+actual['resources']['reserve_ram_gb']<=8
