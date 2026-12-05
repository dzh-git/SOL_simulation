import types
import pytest


def test_memory_optimized_session_uses_supported_launcher_and_is_reused(monkeypatch):
    import mph
    import mph.session
    import check_environment as environment
    from configuration import load_config
    cfg=load_config('config.json'); cfg['simulation']['assembly_memory_mode']='all'
    calls=[]
    server=types.SimpleNamespace(port=2036,stop=lambda:calls.append('stop'))
    client=types.SimpleNamespace(disconnect=lambda:calls.append('disconnect'))
    def fake_server(**kwargs): calls.append(kwargs); return server
    def fake_client(**kwargs): calls.append(kwargs); return client
    monkeypatch.setattr(mph,'Server',fake_server); monkeypatch.setattr(mph,'Client',fake_client)
    def no_normal_start(**kwargs):
        raise AssertionError('Memory optimization request incorrectly used normal startup')
    monkeypatch.setattr(mph,'start',no_normal_start)
    monkeypatch.setattr(mph.session,'client',None)
    monkeypatch.setattr(environment,'_custom_client',None,raising=False)
    monkeypatch.setattr(environment,'_custom_server',None,raising=False)
    monkeypatch.setattr(environment,'_custom_signature',None,raising=False)
    assert environment.start_client(cfg) is client
    assert environment.start_client(cfg) is client
    assert len(calls)==2
    assert calls[0]['arguments']==['-memoptassem','all']
    assert environment.get_server() is server
    different=cfg.copy(); different['simulation']=dict(cfg['simulation'],cores=4)
    with pytest.raises(RuntimeError,match='fresh Python'):
        environment.start_client(different)
