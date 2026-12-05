from itertools import product
import numpy as np
import pytest


def analytic_store(tmp_path):
    from solopt.configuration import default_config, normalized, response_signature
    from solopt.response_database.store import ResponseStore
    from solopt.comsol_backend.background import Z0
    cfg = default_config()
    cfg['physics']['substrate_model'] = 'halfspace'
    cfg['geometry'].update(period_um=.4, cell_width_nm=100.)
    cfg['target'].update(focal_depth_um=1., disk_diameters_nm=[40., 80.])
    cfg['propagation'].update(source_step_nm=20., target_grid_size=16, target_half_width_nm=60.)
    cfg['database']['half_width'] = 1
    cfg['optimization']['recompute_interval'] = 100
    cfg = normalized(cfg)
    store = ResponseStore(tmp_path/'analytic', response_signature(cfg), origin='analytic_test')
    for bits in product('01', repeat=3):
        code = ''.join(bits)
        amplitude = .5+.02*int(code, 2)+.03j
        off = (np.arange(8)+.5)*100e-9/8-50e-9
        e_te, e_tm = np.zeros((3, 8), complex), np.zeros((3, 8), complex)
        h_te, h_tm = np.zeros((3, 8), complex), np.zeros((3, 8), complex)
        e_te[1], e_tm[0] = amplitude, amplitude*(1+.05j)
        h_te[0] = e_te[1]*cfg['physics']['substrate_n']/Z0
        h_tm[1] = -e_tm[0]*cfg['physics']['substrate_n']/Z0
        store.put(code, {'offset_m': off, 'E_TE': e_te, 'H_TE': h_te,
                         'E_TM': e_tm, 'H_TM': h_tm}, {'source': 'analytic_test'})
    return cfg, store


def test_incremental_fields_equal_full_recomputation_for_edge_and_multiple_flips(tmp_path):
    from solopt.nearfield.forward import LocalForwardModel
    cfg, store = analytic_store(tmp_path)
    model = LocalForwardModel(cfg, store, tmp_path/'cache', research=True)
    model.evaluate('001')
    for pattern in ('011', '110', '100', '001'):
        model.evaluate(pattern)
        exact_e, exact_h, _ = model.full_fields(pattern)
        assert np.allclose(model.current_E, exact_e, rtol=1e-11, atol=1e-12)
        assert np.allclose(model.current_H, exact_h, rtol=1e-11, atol=1e-13)


def test_formal_forward_refuses_analytic_or_ungated_data(tmp_path):
    from solopt.nearfield.forward import LocalForwardModel
    cfg, store = analytic_store(tmp_path)
    with pytest.raises(ValueError, match='COMSOL'):
        LocalForwardModel(cfg, store, tmp_path/'cache')


def test_source_allocation_is_checked_before_reconstruction(tmp_path):
    from solopt.nearfield.forward import LocalForwardModel
    cfg, store = analytic_store(tmp_path)
    cfg['resources']['max_array_gb'] = 1e-9
    with pytest.raises(MemoryError):
        LocalForwardModel(cfg, store, tmp_path/'cache', research=True)


def test_database_change_cannot_relabel_cached_fields(tmp_path):
    from solopt.nearfield.forward import LocalForwardModel
    cfg, store = analytic_store(tmp_path)
    model = LocalForwardModel(cfg, store, tmp_path/'cache', research=True)
    model.evaluate('001')
    data = store.get('010')
    store.put('010', {key: value for key, value in data.items() if key != 'metadata'},
              {'source': 'analytic_test', 'revision': 2})
    with pytest.raises(ValueError, match='version'):
        model.evaluate('011')


def test_uniform_two_plane_audit_has_correct_r_t_and_closed_balance(tmp_path):
    from solopt.nearfield.forward import LocalForwardModel
    from solopt.comsol_backend.background import interface_fields, native_to_cylindrical
    cfg, store = analytic_store(tmp_path)
    for code in store.codes:
        row = store.get(code)
        data = {'offset_m': row['offset_m']}
        for pol in ('TE', 'TM'):
            e, h = interface_fields(np.full(8, -100e-9), cfg, pol)
            data['E_'+pol], data['H_'+pol] = native_to_cylindrical(e), native_to_cylindrical(h)
            e, h = interface_fields(np.full(8, 325e-9), cfg, pol)
            data['upper_E_'+pol], data['upper_H_'+pol] = native_to_cylindrical(e), native_to_cylindrical(h)
        store.put(code, data, {'source': 'analytic_test'})
    model = LocalForwardModel(cfg, store, tmp_path/'cache', research=True)
    result = model.finalize('000')
    audit = result['power_audit']
    assert np.isclose(audit['transmission'], .810165066538392, rtol=1e-10)
    assert np.isclose(audit['reflection'], .189834933461608, rtol=1e-10)
    assert audit['balance_relative'] < 1e-12
