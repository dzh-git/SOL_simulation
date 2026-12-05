"""Fixed-K identifiability checks; test fields here are synthetic, never COMSOL."""
import numpy as np
import pytest


def test_pair_changes_only_cells_beyond_the_fixed_four_neighbors():
    from solopt.coupling.fixed_neighborhood import make_plan
    from solopt.configuration import load_config
    plan = make_plan(load_config('configs/local_validation.json'))
    a, b = plan['patterns']
    assert a == '01000111110000010'
    assert b == '10110111110001101'
    assert a[4:13] == b[4:13] == '011111000'
    assert [i for i in range(17) if a[i] != b[i]] == [0, 1, 2, 3, 13, 14, 15, 16]
    assert plan['geometry']['encoded_width_m'] == pytest.approx(1.7e-6)
    assert plan['geometry']['actual_periodic_width_m'] == pytest.approx(2.3e-6)
    assert plan['geometry']['fixed_neighborhood_interval_m'] == pytest.approx([-450e-9, 450e-9])
    assert plan['geometry']['target_interval_m'] == pytest.approx([-50e-9, 50e-9])
    assert plan['budget']['maximum_structure_tasks'] == 2


def test_fixed_incident_scale_detects_phase_and_zero_component_changes():
    from solopt.coupling.fixed_neighborhood import compare_pair
    from solopt.comsol_backend.background import Z0
    offset = np.array([-25e-9, 25e-9])
    e = np.zeros((3, 2), complex)
    h = np.zeros_like(e)
    e[0] = 2
    h[1] = 2 / Z0
    a = {'offset_m': offset, 'E': e, 'H': h}
    # A quadrature difference and a previously zero component must survive.
    changed = e.copy()
    changed[0] += .06j
    changed[2] = .08
    b = {'offset_m': offset, 'E': changed, 'H': h.copy()}
    result = compare_pair(a, b, amplitude=2., incident_n=1.)
    assert result['E']['fixed_incident_vector_l2'] == pytest.approx(.05)
    assert result['E']['fixed_incident_vector_peak'] == pytest.approx(.05)
    assert result['E']['component_fixed_incident_rms'] == pytest.approx([.03, 0., .04])
    assert result['E']['triangle_bound']['at_least_one_error_lower_bound'] == pytest.approx(.025)
    assert result['E']['triangle_bound']['incompatible_with_one_percent_for_both']
    assert result['H']['fixed_incident_vector_l2'] == 0.
    assert result['joint_dimensionless_six_fields']['fixed_incident_vector_l2'] == pytest.approx(.05)


def test_fixed_metric_refuses_grid_changes_and_real_or_nonfinite_fields():
    from solopt.coupling.fixed_neighborhood import compare_pair
    field = {'offset_m': np.array([-25e-9, 25e-9]),
             'E': np.ones((3, 2), complex), 'H': np.ones((3, 2), complex)}
    wrong = {**field, 'offset_m': np.array([-20e-9, 20e-9])}
    with pytest.raises(ValueError, match='grid'):
        compare_pair(field, wrong, 1., 1.)
    for value in (np.ones((3, 2)), np.full((3, 2), np.nan + 0j)):
        wrong = {**field, 'E': value}
        with pytest.raises(ValueError, match='complex|finite'):
            compare_pair(field, wrong, 1., 1.)


def test_central_slicing_discards_arbitrarily_large_remote_fields():
    from solopt.coupling.fixed_neighborhood import central_cell
    x = np.array([-125e-9, -25e-9, 25e-9, 125e-9])
    e = np.tile(np.array([1e9, 2j, 3j, -1e9]), (3, 1))
    h = e / 100
    result = central_cell({'offset_m': x, 'E': e, 'H': h}, 100e-9)
    assert result['offset_m'] == pytest.approx([-25e-9, 25e-9])
    np.testing.assert_array_equal(result['E'], np.tile([2j, 3j], (3, 1)))
    np.testing.assert_array_equal(result['H'], np.tile([.02j, .03j], (3, 1)))


def test_plan_refuses_expanded_or_production_profiles():
    from solopt.coupling.fixed_neighborhood import make_plan
    from solopt.configuration import load_config
    cfg = load_config('configs/local_validation.json')
    cfg['comsol']['supercell_cells'] = 19
    with pytest.raises(ValueError, match='17'):
        make_plan(cfg)


def test_cli_dry_run_preserves_source_config_and_never_calls_solver(tmp_path, monkeypatch):
    from pathlib import Path
    import json
    from tools import check_fixed_neighborhood as tool
    source = Path('results/all_20261204_225919_63a01058/validation/jobs/P1_reference_random_405_9c6856cbb0')
    if not source.is_dir():
        pytest.skip('Retained local reference is not installed')

    def forbidden(*args, **kwargs):
        raise AssertionError('Dry run must not start any worker or COMSOL process')

    monkeypatch.setattr(tool, 'run_task', forbidden)
    assert tool.main(['--reference-job', str(source), '--output-root', str(tmp_path)]) == 0
    run = next(tmp_path.iterdir())
    plan = json.loads((run/'diagnostic_plan.json').read_text(encoding='utf8'))
    snapshot = json.loads((run/'config_snapshot.json').read_text(encoding='utf8'))
    original = json.loads((source/'task.json').read_text(encoding='utf8'))
    assert snapshot == original['config']
    assert plan['reuse_reference']['pattern'] == original['pattern']
    assert plan['budget']['planned_new_structure_tasks'] == 1
    assert plan['budget']['planned_new_polarization_solves'] == 2
    assert not (run/'fixed_neighborhood_summary.json').exists()


def test_slicing_self_check_checks_export_grid_and_full_scan():
    from solopt.coupling.fixed_neighborhood import slicing_self_check
    from solopt.configuration import load_config
    cfg = load_config('configs/local_validation.json')
    dr = cfg['si']['cell_width_m']
    x = (np.arange(8)+.5)*dr/8-dr/2
    fields = {'offset_m': x, 'E': np.ones((3, 8), complex), 'H': np.ones((3, 8), complex),
              'scan_x_m': np.array([-100e-9, -20e-9, 20e-9, 100e-9]),
              'scan_E': np.ones((3, 4), complex), 'scan_H': np.ones((3, 4), complex)}
    assert slicing_self_check(fields, cfg)['passed']
    fields['offset_m'] = x + 1e-9
    assert not slicing_self_check(fields, cfg)['passed']


def test_relocated_fixed_plan_prefers_local_source_and_ignores_path_only_in_identity(tmp_path):
    from tools.check_fixed_neighborhood import relocated_reference,plan_identity
    from solopt.response_database.store import file_hash
    old=tmp_path/'old'/'results'/'reference'/'attempt'
    newroot=tmp_path/'new';new=newroot/'results'/'reference'/'attempt'
    for folder in (old,new):
        folder.mkdir(parents=True)
        (folder/'task.json').write_text('{}')
        (folder/'solved_TE.mph').write_bytes(b'test-only')
        (folder/'solved_TM.mph').write_bytes(b'test-only')
    original={'reuse_reference':{'directory':str(old),'task_sha256':file_hash(old/'task.json'),'files':{'a':'same'}}}
    current={'reuse_reference':{'directory':str(new),'task_sha256':file_hash(new/'task.json'),'files':{'a':'same'}}}
    assert relocated_reference(newroot,original)==new
    assert plan_identity(original)==plan_identity(current)
    current['reuse_reference']['files']['a']='changed'
    assert plan_identity(original)!=plan_identity(current)


def test_old_parent_completion_resolves_local_attempt_basename_even_if_original_exists(tmp_path):
    import json
    from tools.check_fixed_neighborhood import source_attempt
    old=tmp_path/'original'/'attempt_123';old.mkdir(parents=True)
    job=tmp_path/'moved'/'job';local=job/'attempt_123';local.mkdir(parents=True)
    for folder in (old,local):
        (folder/'solved_TE.mph').write_bytes(b'test only')
        (folder/'solved_TM.mph').write_bytes(b'test only')
    (job/'completed.json').write_text(json.dumps({'artifact_directory':str(old)}))
    assert source_attempt(job)==local
