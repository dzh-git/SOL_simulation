from pathlib import Path
import json,subprocess,sys
import pytest


@pytest.mark.parametrize('key',['substrate_kappa','ring_kappa'])
def test_preflight_rejects_lossy_config_instead_of_silently_predicting_zero_absorption(tmp_path,key):
    root=Path(__file__).resolve().parents[1]
    cfg=json.loads((root/'configs/output_disk_200nm.json').read_text(encoding='utf8'))
    cfg['physics'][key]=.01
    path=tmp_path/'lossy.json';path.write_text(json.dumps(cfg),encoding='utf8')
    run=subprocess.run([sys.executable,'-X','utf8',str(root/'tools/run_grid_vie.py'),
        '--config',str(path),'--preflight-only'],capture_output=True,text=True,encoding='utf8')
    assert run.returncode!=0
    assert 'lossless' in run.stdout+run.stderr
