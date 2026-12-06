from pathlib import Path
import json
import pytest
from solopt.configuration import write_json


def test_atomic_json_retries_transient_windows_reader_lock(tmp_path,monkeypatch):
    p=tmp_path/'state.json';p.write_text('{"old":true}')
    original=Path.replace;blocked=[True,True]
    def replace(source,target):
        if source.name=='state.json.writing' and blocked:
            blocked.pop();raise PermissionError('Transient reader prevents FILE_SHARE_DELETE')
        return original(source,target)
    monkeypatch.setattr(Path,'replace',replace)
    write_json(p,{'new':True})
    assert json.loads(p.read_text())=={'new':True}
    assert not(p.with_name('state.json.writing')).exists()


def test_atomic_json_preserves_previous_state_on_persistent_denial(tmp_path,monkeypatch):
    p=tmp_path/'state.json';p.write_text('{"old":true}')
    def denied(*args):raise PermissionError('Persistent denial')
    monkeypatch.setattr(Path,'replace',denied)
    with pytest.raises(PermissionError):write_json(p,{'new':True})
    assert json.loads(p.read_text())=={'old':True}
