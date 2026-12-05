def test_readonly_environment_reports_disk_space_without_starting_solver():
    from solopt.comsol_backend.worker import environment
    value = environment()
    assert value['disk_free_bytes'] > 0
    assert value['license_status'] == 'not_retested'


def test_low_memory_server_uses_supported_assembly_flag(monkeypatch):
    import mph
    from types import SimpleNamespace
    from solopt.comsol_backend.model import start_server
    from solopt.configuration import load_config
    cfg=load_config('configs/local_validation.json');cfg['comsol']['assembly_memory_mode']='all'
    calls=[];server=SimpleNamespace(port=2036,stop=lambda:None);client=SimpleNamespace()
    monkeypatch.setattr(mph,'Server',lambda **kwargs:calls.append(kwargs) or server)
    monkeypatch.setattr(mph,'Client',lambda **kwargs:client)
    assert start_server(cfg)==(client,server)
    assert calls[0]['arguments']==['-memoptassem','all']
