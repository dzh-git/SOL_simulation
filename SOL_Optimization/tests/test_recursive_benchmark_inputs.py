from pathlib import Path
import subprocess,sys,json
from solopt.configuration import load_config


def test_recursive_benchmark_worker_refuses_loss_instead_of_dropping_kappa(tmp_path):
    root=Path(__file__).resolve().parents[1];cfg=load_config(root/'configs/output_disk_200nm.json')
    cfg['physics']['ring_kappa']=.02
    r={'snapshot':str(root),'config':cfg,'pattern':'100','n':8,'nz':8,'kernel':'recursive','output':str(tmp_path)}
    p=tmp_path/'request.json';p.write_text(json.dumps(r),encoding='utf8')
    result=subprocess.run([sys.executable,'-X','utf8',str(root/'tools/benchmark_recursive_vie.py'),'--_worker',str(p)],capture_output=True,text=True,encoding='utf8')
    assert result.returncode!=0
    assert 'lossless'in result.stdout+result.stderr
    assert not(tmp_path/'prediction.npz').exists()
