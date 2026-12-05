"""Workflow safety tests do not invoke COMSOL or manufacture solver fields."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from solopt.configuration import load_config, response_signature
from solopt.response_database.store import ResponseStore


def config():
    return load_config(Path(__file__).resolve().parents[1]/'configs/local_validation.json')


def test_baseline_failure_stops_solver_queue_and_production(tmp_path, monkeypatch):
    from solopt.coupling import experiments as e
    cfg = config()
    store = ResponseStore(tmp_path/'db', response_signature(cfg))
    calls = []
    worker_calls = []
    def failed(*args, **kwargs):
        calls.append('background')
        return {'passed': False, 'worst_error': .43, 'findings': ['TM baseline failed']}
    monkeypatch.setattr(e, '_background_check', failed)
    def worker(*args, **kwargs):
        worker_calls.append(kwargs['pattern'])
        return {}
    monkeypatch.setattr(e, 'run_task', worker)
    gate = e.run_validation(cfg, tmp_path/'validation', store)
    assert calls == ['background']
    assert len(worker_calls) == 1
    assert gate['passed'] is False
    assert gate['checks']['background'] is False
    assert gate['status'] == 'stopped_background'
    assert (tmp_path/'validation/validation_gate.json').is_file()


def test_finite_scope_cannot_publish_production_gate():
    from solopt.coupling.experiments import make_gate
    cfg = config()
    gate = make_gate(cfg, {k: True for k in ('background','numerical','locality','reconstruction')}, [])
    assert not gate['passed']
    assert gate['tested_scope']['full_sweep'] is False


def test_full_scope_without_measured_stage_evidence_still_cannot_pass():
    from solopt.coupling.experiments import make_gate
    cfg=config()
    cfg['locality']['full_sweep']=True
    gate=make_gate(cfg,{k:True for k in ('background','numerical','locality','reconstruction')},[])
    assert not gate['passed']


def test_periodic_resampling_preserves_cell_center_phase():
    import numpy as np
    from solopt.coupling.experiments import periodic_resample
    old,new=20,21
    a=(np.arange(old)+.5)/old-.5
    b=(np.arange(new)+.5)/new-.5
    xx,yy=np.meshgrid(a,a,indexing='xy')
    tx,ty=np.meshgrid(b,b,indexing='xy')
    field=np.array([np.exp(2j*np.pi*(3*xx-2*yy))]*3)
    expected=np.array([np.exp(2j*np.pi*(3*tx-2*ty))]*3)
    np.testing.assert_allclose(periodic_resample(field,new,new),expected,atol=2e-14)


def test_patterned_numerical_gate_covers_both_topologies(tmp_path,monkeypatch):
    from solopt.coupling import experiments as e
    calls=[]
    def job(cfg,kind,pattern,label):
        calls.append((pattern,cfg['comsol']['mesh_scale'],cfg['comsol']['pml_nm']))
        return {},tmp_path/str(len(calls))
    monkeypatch.setattr(e,'_central_comparison',lambda *a: ({'TE':{'E':0.,'H':0.},'TM':{'E':0.,'H':0.}},0.))
    result=e.patterned_numerical_check(config(),job)
    assert result['passed']
    assert {p for p,_,_ in calls} >= {'010','101'}
    for pattern in ('010','101'):
        rows=[row for row in calls if row[0]==pattern]
        assert len(rows)==3
        assert len({scale for _,scale,_ in rows})==2
        assert len({pml for _,_,pml in rows})==2


def test_efficiency_gate_uses_relative_errors_and_explicit_zero_rule():
    from solopt.coupling.experiments import efficiency_errors
    result=efficiency_errors([1e-4,.1],[2e-4,.103])
    assert result['passed'] is False
    assert result['relative_errors'][0]==1.
    assert efficiency_errors([0.,1e-10],[1e-8,2e-10])['passed']


def test_full_background_coverage_and_remote_completions_keep_window():
    from solopt.coupling.experiments import reference_patterns,remote_completions
    cfg=config();cfg['locality']['full_sweep']=True
    patterns=reference_patterns(cfg,129)
    assert {'0011','fresnel','wide_block','narrow_gap'}.issubset({name for name,_ in patterns})
    central=patterns[0][1];center=len(central)//2
    variants=remote_completions(central,2,405,full=True)
    assert {'zeros','ones','periodic','random'}==set(variants)
    for pattern in variants.values():
        assert pattern[center-2:center+3]==central[center-2:center+3]


def test_missing_solver_exports_never_enter_database(tmp_path, monkeypatch):
    from solopt.coupling import experiments as e
    cfg = config()
    store = ResponseStore(tmp_path/'db', response_signature(cfg))
    monkeypatch.setattr(e, 'run_task', lambda *a, **k: {'source': 'COMSOL'})
    with pytest.raises((FileNotFoundError, ValueError), match='fields|export|solved'):
        e.build_responses(cfg, store, ['000'], tmp_path/'jobs')
    assert store.codes == ()


def test_resume_rejects_any_snapshot_change(tmp_path):
    from solopt.coupling.experiments import workflow_snapshot
    cfg = config()
    workflow_snapshot(cfg, tmp_path)
    changed = deepcopy(cfg)
    changed['target']['focal_depth_um'] += .1
    with pytest.raises(ValueError, match='snapshot'):
        workflow_snapshot(changed, tmp_path, resume=True)
    with pytest.raises(FileExistsError):
        workflow_snapshot(cfg, tmp_path)


def test_huge_enumeration_rejected_before_allocating():
    from solopt.coupling.experiments import enumerate_codes
    cfg = config()
    cfg['database']['half_width'] = 10000
    with pytest.raises(ValueError, match='enumeration|budget|max_codes'):
        enumerate_codes(cfg)


def test_database_namespaces_physics_and_keeps_period_gates_separate():
    from solopt.cli import database_namespace,gate_filename
    first=config();changed=deepcopy(first)
    changed['physics']['ring_n']+=.01
    assert database_namespace(first)!=database_namespace(changed)
    period=deepcopy(first);period['geometry']['period_um']*=2
    assert database_namespace(first)==database_namespace(period)
    assert gate_filename(first)!=gate_filename(period)


def test_failure_report_remains_readable_without_fields(tmp_path):
    from solopt.reporting.report import write_report
    (tmp_path/'validation').mkdir()
    (tmp_path/'validation/validation_gate.json').write_text(json.dumps({
        'passed': False, 'status': 'stopped_background', 'findings': ['TM baseline failed'],
        'checks': {'background': False}, 'tested_scope': {'full_sweep': False}}))
    result = write_report(tmp_path)
    assert Path(result['html']).is_file()
    markdown = Path(result['markdown']).read_text(encoding='utf8')
    assert 'TM baseline failed' in markdown
    assert 'null' in markdown
    assert '未验证' in markdown
    assert not list((tmp_path/'report').glob('*.png'))
