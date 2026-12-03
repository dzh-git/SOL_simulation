"""Actual integration check, including independent stages and a lossy material.

No mocked COMSOL data. Each saved field comes from a real EWFD solve.
Run only after the solver-backed baseline suite; creates new output folders.
"""
from pathlib import Path
import sys
import copy
import time
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from main import main,new_run
from configuration import load_config,write_json

cfg=load_config('config.json')
out=new_run(prefix='stages')
records=[]
for stage in ['check','build','solve','export','propagate','analyze']:
    start=time.perf_counter()
    main(['--stage',stage,'--run-dir',str(out)])
    records.append({'stage':stage,'status':'completed','seconds':time.perf_counter()-start})
    write_json(out/'stage_integration_report.json',records)

# Exercise real saved-field analysis override persistence, then restore defaults.
over=copy.deepcopy(cfg); over['propagation']['signal_radius_nm']=250.
write_json(out/'analysis_override_test.json',over)
main(['--stage','analyze','--run-dir',str(out),'--config',str(out/'analysis_override_test.json')])
main(['--stage','analyze','--run-dir',str(out)])
metrics=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
assert abs(metrics['definitions']['signal_region_radius_m']-250e-9)<1e-20
records.append({'stage':'analysis_config_persistence','status':'passed_on_actual_saved_fields'})
main(['--stage','analyze','--run-dir',str(out),'--config','config.json'])
write_json(out/'stage_integration_report.json',records)

lossy=copy.deepcopy(cfg)
lossy['case_label']='LOSSY_MATERIAL_INTEGRATION_TEST_NOT_A_SOL_DESIGN'
lossy['materials']['ring_k']=0.02
lossy['materials']['substrate_k']=0.005
lossy_out=new_run(prefix='lossy')
write_json(lossy_out/'lossy_config.json',lossy)
main(['--stage','all','--run-dir',str(lossy_out),'--config',str(lossy_out/'lossy_config.json')])
flux=json.loads((lossy_out/'flux_summary.json').read_text(encoding='utf-8'))
if flux['absorbed_power_W']<=0:
    raise AssertionError('Passive lossy material did not absorb positive power')
summary={'independent_stage_directory':str(out),'lossy_directory':str(lossy_out),
         'stages':records,'lossy_flux':flux}
write_json(Path('results')/'integration_summary.json',summary)
print(json.dumps(summary,indent=2),flush=True)
