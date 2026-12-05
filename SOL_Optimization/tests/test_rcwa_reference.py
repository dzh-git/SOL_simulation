"""Independent Fourier-modal diagnostics: physical tests, not FEM gates."""
import importlib.util
import json

import numpy as np
import pytest
from scipy.constants import physical_constants

Z0 = physical_constants['characteristic impedance of vacuum'][0]


def rcwa_class():
    assert importlib.util.find_spec('solopt.coupling.rcwa1d') is not None, 'RCWA diagnostic is not implemented'
    from solopt.coupling.rcwa1d import RCWA1D
    return RCWA1D


def make_solver(pattern, polarization, harmonics=21, **updates):
    settings = dict(period_m=2.3e-6, wavelength_m=405e-9, height_m=150e-9,
                    incident_index=1., substrate_index=2.544217266837,
                    relief_index=2.544217266837, void_index=1.,
                    cell_width_m=100e-9, pattern=pattern,
                    polarization=polarization, harmonics=harmonics)
    settings.update(updates)
    return rcwa_class()(**settings)


@pytest.mark.parametrize('polarization', ['TE', 'TM'])
@pytest.mark.parametrize('covered', [False, True])
def test_uniform_halfspace_has_raised_fresnel_phase_and_physical_poynting(polarization, covered):
    solver = make_solver('111' if covered else '000', polarization, uniform=covered)
    x = np.linspace(-1e-6, 1e-6, 7)
    depth = 100e-9
    e, h = solver.fields(x, -depth)
    ng, k0, height = 2.544217266837, 2*np.pi/405e-9, 150e-9 if covered else 0.
    expected = 2/(1+ng)*np.exp(-1j*k0*(ng*depth+(ng-1)*height))
    electric_axis, magnetic_axis, magnetic_sign = (1, 0, 1) if polarization == 'TE' else (0, 1, -1)
    np.testing.assert_allclose(e[electric_axis], expected, atol=2e-12)
    np.testing.assert_allclose(h[magnetic_axis], magnetic_sign*ng*expected/Z0, atol=2e-14)
    assert np.max(abs(np.delete(e, electric_axis, axis=0))) < 1e-12
    assert solver.power['R'] == pytest.approx(((1-ng)/(1+ng))**2, abs=2e-12)
    assert solver.power['T'] == pytest.approx(4*ng/(1+ng)**2, abs=2e-12)
    assert abs(solver.power['closed_balance']) < 2e-12
    assert np.all(np.cross(e.T, h.T.conj()).real[:, 2] < 0)


def test_centered_binary_strip_uses_exact_complex_fourier_coefficients():
    solver = make_solver('10', 'TE', harmonics=5, period_m=400e-9,
                         relief_index=2., substrate_index=1.5)
    # One 100nm block spans [-100,0]nm within a 400nm period.
    coeff = solver.permittivity_coefficients(np.array([0, 1, -1]))
    wanted1 = .75*np.sinc(.25)*np.exp(-1j*np.pi/4)
    np.testing.assert_allclose(coeff, [1.75, wanted1, wanted1.conjugate()], atol=2e-14)


@pytest.mark.parametrize('polarization', ['TE', 'TM'])
def test_patterned_lossless_power_closure_and_normal_incidence_reciprocity(polarization):
    # Subwavelength in both halfspaces: only the normal channel carries power.
    common = dict(period_m=150e-9, cell_width_m=25e-9, harmonics=41)
    down = make_solver('010110', polarization, **common)
    up = make_solver('010110', polarization, incident_index=2.544217266837,
                     substrate_index=1., **common)
    assert abs(down.power['closed_balance']) < 1e-10
    assert abs(up.power['closed_balance']) < 1e-10
    assert down.power['T'] == pytest.approx(up.power['T'], abs=1e-10)
    assert down.power['side_flux'] == 0
    assert down.power['absorption'] == 0


@pytest.mark.parametrize('polarization', ['TE', 'TM'])
def test_transmitted_fields_match_maxwell_and_converge_with_harmonics(polarization):
    x = np.linspace(-200e-9, 200e-9, 31)
    coarse = make_solver('010', polarization, harmonics=21)
    fine = make_solver('010', polarization, harmonics=41)
    reference = make_solver('010', polarization, harmonics=81)
    ec, _ = coarse.fields(x, -100e-9)
    ef, _ = fine.fields(x, -100e-9)
    er, _ = reference.fields(x, -100e-9)
    assert np.linalg.norm(ef-er) < np.linalg.norm(ec-er)
    orders = reference.order_fields(-100e-9)
    e, h = orders['E'], orders['H']
    wavevector = np.array([reference.q_m, np.zeros_like(reference.q_m), -reference.beta_substrate])
    np.testing.assert_allclose(np.cross(wavevector.T, e.T).T/(reference.k0*Z0), h, atol=1e-12)
    np.testing.assert_allclose(np.sum(wavevector*e, axis=0), 0, atol=1e-6)
    e2, _ = reference.fields(x, -175e-9)
    assert np.isfinite(e2).all()
    assert np.max(reference.beta_substrate.imag) <= 0


def test_diagnostic_rejects_loss_and_invalid_truncation_instead_of_fabricating_absorption():
    with pytest.raises(ValueError, match='lossless'):
        make_solver('010', 'TM', relief_index=2.5-.01j)
    with pytest.raises(ValueError, match='odd'):
        make_solver('010', 'TE', harmonics=20)


def test_zero_incident_evanescent_orders_do_not_overflow_far_above_layer():
    solver = make_solver('010', 'TM', harmonics=81)
    with np.errstate(over='raise', invalid='raise'):
        e, h = solver.fields(np.array([0.]), 100e-6)
    assert np.isfinite(e).all() and np.isfinite(h).all()


def test_saved_job_comparison_preserves_analytic_fixture_label_and_checks_both_grids(tmp_path):
    tool_path = __import__('pathlib').Path(__file__).resolve().parents[1]/'tools/check_rcwa_reference.py'
    assert tool_path.is_file(), 'Saved-field comparison tool is not implemented'
    spec = importlib.util.spec_from_file_location('rcwa_check_tool', tool_path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    source = tmp_path/'analytic_fixture'
    source.mkdir()
    cfg = json.loads((tool_path.parents[1]/'configs/local_validation.json').read_text(encoding='utf8'))
    task = {'kind': 'planar', 'pattern': '000', 'uniform': False, 'config': cfg}
    (source/'task.json').write_text(json.dumps(task), encoding='utf8')
    ng, depth = cfg['physics']['substrate_n'], 100e-9
    value = 2/(1+ng)*np.exp(-1j*2*np.pi*ng*depth/405e-9)
    x = np.linspace(-1.15e-6, 1.15e-6, 231)
    central = np.linspace(-40e-9, 40e-9, 8)
    for pol in ('TE', 'TM'):
        e, h = np.zeros((3, len(x)), complex), np.zeros((3, len(x)), complex)
        ei, hi, sign = (1, 0, 1) if pol == 'TE' else (0, 1, -1)
        e[ei], h[hi] = value, sign*ng*value/Z0
        np.savez(source/f'fields_{pol}.npz', offset_m=central, E=e[:, :8], H=h[:, :8],
                 scan_x_m=x, scan_E=e, scan_H=h,
                 metadata_json=json.dumps({'source': 'analytic test fixture; NOT COMSOL'}))
    rows = tool.compare_saved_job(source, [5, 9], tmp_path/'outputs')
    assert len(rows) == 4
    assert all(row['comparison_source'] == 'analytic test fixture; NOT COMSOL' for row in rows)
    assert all(max(row['central_errors'].values()) < 1e-12 for row in rows)
    assert all(max(row['full_scan_errors'].values()) < 1e-12 for row in rows)
    assert all(row['rcwa_convergence_to_finest']['E'] < 1e-12 for row in rows)
    assert len(list((tmp_path/'outputs').glob('*.npz'))) == 4
