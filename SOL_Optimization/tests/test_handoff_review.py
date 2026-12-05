import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pytest
from solopt.configuration import load_config


def config():
    return load_config(Path(__file__).parents[1]/'configs/local_validation.json')


def test_resume_prefers_relocated_attempt_even_when_old_path_still_exists(tmp_path):
    from solopt.comsol_backend.worker import run_task
    cfg=config();old=tmp_path/'old';attempt=old/'attempt_original'
    attempt.mkdir(parents=True)
    task={'config':cfg,'kind':'planar','pattern':'010','uniform':False}
    (old/'task.json').write_text(json.dumps(task))
    (old/'completed.json').write_text(json.dumps({'source':'unit_test_not_COMSOL','artifact_directory':str(attempt)}))
    moved=tmp_path/'moved';shutil.copytree(old,moved)
    result=run_task(cfg,moved,'planar','010',resume=True)
    assert Path(result['artifact_directory']) == moved/'attempt_original'
    assert json.loads((moved/'completed.json').read_text())['artifact_directory'] == str(attempt)


def test_legacy_relocation_needs_manifest_for_the_paired_model_and_export(tmp_path):
    from solopt.response_database.provenance import resolve_exported_model
    from solopt.response_database.store import file_hash
    directory=tmp_path/'job';directory.mkdir()
    model=directory/'solved_TM.mph';model.write_bytes(b'UNIT fixture, not a COMSOL model')
    export=directory/'fields_TM.npz';export.write_bytes(b'UNIT fixture, not solver data')
    metadata={'source_model':str(tmp_path/'original'/'solved_TM.mph')}
    with pytest.raises(ValueError,match='manifest'):
        resolve_exported_model(export,metadata)
    rows=[{'path':p.relative_to(tmp_path).as_posix(),'sha256':file_hash(p)} for p in (model,export)]
    (tmp_path/'DELIVERY_MANIFEST.json').write_text(json.dumps({'files':rows}))
    assert resolve_exported_model(export,metadata) == model
    model.write_bytes(b'modified unit fixture')
    with pytest.raises(ValueError,match='checksum'):
        resolve_exported_model(export,metadata)


def header_zip(path,shape):
    import io
    buffer=io.BytesIO()
    np.lib.format.write_array_header_1_0(buffer,{'descr':'<c16','fortran_order':False,'shape':shape})
    with zipfile.ZipFile(path,'w') as archive:
        for key in ('E','H'):
            archive.writestr(key+'.npy',buffer.getvalue())


def test_source_size_rejected_from_headers_before_decompression(tmp_path):
    from solopt.postprocessing import preflight_saved_arrays
    path=tmp_path/'header_only.npz';header_zip(path,(3,1000000,1000000))
    with pytest.raises(MemoryError):
        preflight_saved_arrays(path,config(),False)


def test_tiny_source_cannot_bypass_huge_target_memory_budget(tmp_path):
    from solopt.postprocessing import preflight_saved_arrays
    path=tmp_path/'header_only.npz';header_zip(path,(3,8,8))
    cfg=config();cfg['propagation']['target_grid_size']=1000000
    with pytest.raises(MemoryError):
        preflight_saved_arrays(path,cfg,False)


def test_known_3d_analytic_baseline_uses_numerical_floor_not_reconstruction_tolerance():
    from solopt.comsol_backend.background import uniform_transmitted
    from solopt.coupling.experiments import _uniform_height_check
    cfg=config();height=cfg['si']['height_m']
    e,h=uniform_transmitted(cfg['si']['extraction_depth_m'],cfg,height)
    actual={'E':np.broadcast_to(e[:,None,None],(3,8,8)) * 1.02,
            'H':np.broadcast_to(h[:,None,None],(3,8,8)) * 1.02}
    assert not _uniform_height_check(actual,cfg,height)['passed']


def test_invalid_new_response_power_audit_is_rejected_before_insertion(tmp_path):
    from solopt.coupling.experiments import _put_response
    class EmptyStore:
        origin='COMSOL'
        from solopt.configuration import response_signature
        signature=response_signature(config())
    audit={'incident_power':1.,'transmission':.8,'reflection':.5,'side_outward':[0.,0.],
           'side_net':0.,'absorption':0.,'closed_box_residual':.3,'balance_relative':.3}
    with pytest.raises(ValueError,match='power audit'):
        _put_response(config(),EmptyStore(),'010',tmp_path,{'source':'COMSOL','power_audits':{'TE':audit,'TM':audit}})
