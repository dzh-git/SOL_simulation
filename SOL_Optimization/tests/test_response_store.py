import numpy as np
import pytest


def test_missing_response_is_explicit_and_wrong_signature_is_rejected(tmp_path):
    from solopt.response_database.store import ResponseStore, MissingResponses
    store = ResponseStore(tmp_path/'db', 'signature-a')
    with pytest.raises(MissingResponses) as error:
        store.get('010')
    assert error.value.codes == ('010',)
    with pytest.raises(ValueError, match='signature'):
        ResponseStore(tmp_path/'db', 'signature-b')


def test_complex_response_roundtrip_requires_real_solver_provenance(tmp_path):
    from solopt.response_database.store import ResponseStore
    store = ResponseStore(tmp_path/'db', 'signature')
    data = {key: np.ones((3, 4), complex)*(1+.3j)
            for key in ['E_TE', 'H_TE', 'E_TM', 'H_TM']}
    data['offset_m'] = np.linspace(-1, 1, 4)
    with pytest.raises(ValueError, match='COMSOL'):
        store.put('010', data, {'source': 'synthetic'})
    # An explicitly labeled mathematical test store is separate from COMSOL data.
    analytic = ResponseStore(tmp_path/'analytic', 'signature', origin='analytic_test')
    analytic.put('010', data, {'source': 'analytic_test'})
    loaded = analytic.get('010')
    assert np.array_equal(loaded['H_TM'], data['H_TM'])
    assert analytic.version != 'empty'


def test_gate_requires_matching_signature_and_successful_findings(tmp_path):
    from solopt.response_database.store import require_gate
    from solopt.configuration import write_json
    path = tmp_path/'gate.json'
    write_json(path, {'response_signature': 'a', 'passed': False})
    with pytest.raises(ValueError, match='failed'):
        require_gate(path, 'a')
    write_json(path, {'response_signature': 'b', 'passed': True})
    with pytest.raises(ValueError, match='signature'):
        require_gate(path, 'a')
