"""Analytic source checks, never COMSOL data or a fabricated solver result."""
import importlib.util
import numpy as np
import pytest
from scipy.constants import c, mu_0

LAMBDA = 405e-9
PERIOD = 2.3e-6
Z0 = c*mu_0


def audit(*args, **kwargs):
    assert importlib.util.find_spec('solopt.comsol_backend.incident') is not None, 'Incident audit is missing'
    from solopt.comsol_backend.incident import incident_audit
    return incident_audit(*args, **kwargs)


def wave(shape, z, order=(0, 0), upward=False, electric=(1., 0.), amplitude=1., index=1.):
    ny, nx = shape
    x = (np.arange(nx)+.5)*PERIOD/nx-PERIOD/2
    y = (np.arange(ny)+.5)*PERIOD/ny-PERIOD/2
    qx, qy = 2*np.pi*np.asarray(order)/PERIOD
    k = 2*np.pi*index/LAMBDA
    beta = np.sqrt(k*k-qx*qx-qy*qy+0j)
    if beta.imag > 0:
        beta = -beta
    kz = beta if upward else -beta
    ex, ey = electric
    vector = amplitude*np.array([ex, ey, -(qx*ex+qy*ey)/kz])
    magnetic = np.cross([qx, qy, kz], vector)/(2*np.pi*c/LAMBDA*mu_0)
    phase = np.exp(-1j*(qx*x[None, :]+qy*y[:, None]+kz*z))
    return vector[:, None, None]*phase, magnetic[:, None, None]*phase


@pytest.mark.parametrize('shape', [(11, 13), (12, 14)])
def test_prescribed_incident_phase_and_reflection_are_separated_on_odd_even_grids(shape):
    z = 275e-9
    e, h = wave(shape, z)
    er, hr = wave(shape, z, upward=True, amplitude=.3+.2j)
    result = audit(e+er, h+hr, PERIOD, LAMBDA, 1., z)
    assert result['passed']
    assert result['zero_order_global_phase_amplitude_relative'] == pytest.approx([1., 0.], abs=1e-12)
    assert result['zero_order_fixed_scale_field_error'] < 1e-12
    assert result['incoming_power_ratio'] == pytest.approx(1., abs=1e-12)
    assert result['reflection_prescribed_incident_power'] == pytest.approx(.13, abs=1e-12)
    assert result['nonzero_incoming_all_order_field_fraction'] < 1e-12
    assert result['prescribed_incident_power'] == pytest.approx(PERIOD**2/(2*Z0))
    assert result['unit'] == 'W'


@pytest.mark.parametrize('factor', [.85, np.exp(.4j)])
def test_wrong_incident_is_rejected_even_when_net_balance_is_exactly_zero(factor):
    # A wrong source and a passive outgoing split can still give perfect balance.
    z = 230e-9
    e, h = wave((10, 12), z, amplitude=factor)
    er, hr = wave((10, 12), z, upward=True, amplitude=.2*factor)
    result = audit(e+er, h+hr, PERIOD, LAMBDA, 1., z)
    assert not result['passed']
    assert result['zero_order_fixed_scale_field_error'] == pytest.approx(abs(factor-1))
    assert result['zero_order_global_phase_amplitude_relative'] == pytest.approx([float(np.real(factor)), float(np.imag(factor))])
    # The former assumed-source definition would declare R+T=1 identically.
    transmitted = .96*abs(factor)**2
    assumed_r = 1.-transmitted
    assert assumed_r+transmitted-1. == 0.
    assert result['reflection_prescribed_incident_power'] == pytest.approx(.04*abs(factor)**2)


@pytest.mark.parametrize('polarization,electric', [('TE', (0., 1.)), ('TM', (1., 0.))])
def test_2d_strip_has_correct_physical_polarization_and_power_per_length(polarization, electric):
    z = 250e-9
    e, h = wave((2, 13), z, electric=electric, amplitude=2., index=1.2)
    result = audit(e[:, 0], h[:, 0], PERIOD, LAMBDA, 1.2, z, amplitude=2., polarization=polarization)
    assert result['passed']
    assert result['unit'] == 'W/m'
    assert result['dimension'] == 2
    assert result['prescribed_incident_power'] == pytest.approx(1.2*4*PERIOD/(2*Z0))
    assert result['incoming_power_ratio'] == pytest.approx(1., abs=1e-12)
    wrong = audit(e[:, 0], h[:, 0], PERIOD, LAMBDA, 1.2, z, amplitude=2.,
                  polarization='TM' if polarization == 'TE' else 'TE')
    assert not wrong['passed']


def test_oblique_reflected_order_uses_normal_flux_without_becoming_incident_contamination():
    z = 250e-9
    e, h = wave((11, 13), z)
    er, hr = wave((11, 13), z, order=(2, 0), upward=True, electric=(0., 1.), amplitude=.3)
    result = audit(e+er, h+hr, PERIOD, LAMBDA, 1., z)
    normal_cosine = np.sqrt(1.-(2*LAMBDA/PERIOD)**2)
    assert result['passed']
    assert result['reflection_prescribed_incident_power'] == pytest.approx(.09*normal_cosine, abs=1e-12)
    assert result['nonzero_incoming_all_order_field_fraction'] < 1e-12


def test_spurious_oblique_incident_order_is_rejected_without_changing_zero_order():
    z = 250e-9
    e, h = wave((12, 14), z)
    ei, hi = wave((12, 14), z, order=(1, 0), electric=(0., 1.), amplitude=.02)
    result = audit(e+ei, h+hi, PERIOD, LAMBDA, 1., z)
    assert not result['passed']
    assert result['zero_order_fixed_scale_field_error'] < 1e-12
    assert result['nonzero_incoming_all_order_field_fraction'] == pytest.approx(.02, abs=1e-12)


def test_unresolved_grazing_field_cannot_silently_pass_incident_gate():
    # At a Rayleigh threshold the two directional admittances are singular.
    # Such an order must be reported as unresolved, rather than erased to pass.
    z = 250e-9
    e, h = wave((10, 12), z)
    x = (np.arange(12)+.5)*LAMBDA/12-LAMBDA/2
    grazing = .02*np.exp(-2j*np.pi*x/LAMBDA)
    e[1] += grazing[None, :]
    h[2] += grazing[None, :]/Z0
    result = audit(e, h, LAMBDA, LAMBDA, 1., z)
    assert not result['passed']
    assert result['unresolved_grazing_E_field_fraction'] == pytest.approx(.02, abs=1e-12)
    assert not result['checks']['resolved_directional_orders']


def test_incident_audit_rejects_loss_nonfinite_and_non_cartesian_layouts():
    e, h = wave((12, 14), 250e-9)
    with pytest.raises(ValueError, match='lossless'):
        audit(e, h, PERIOD, LAMBDA, 1.-.01j, 250e-9)
    with pytest.raises(ValueError, match='finite'):
        audit(e, h, PERIOD, LAMBDA, 1., np.nan)
    with pytest.raises(ValueError, match='shape'):
        audit(e[0], h[0], PERIOD, LAMBDA, 1., 250e-9)
    with pytest.raises(ValueError, match='finite'):
        audit(e, h, PERIOD, np.nan, 1., 250e-9)

def test_closed_balance_cannot_override_a_failed_measured_source():
    from solopt.coupling.experiments import audit_acceptance
    audit={'incident_power':1.,'side_outward':[0.,0.,0.,0.],'transmission':.8,'reflection':.2,
           'absorption':0.,'closed_box_residual':0.,'balance_relative':0.,
           'incident_source_check':{'passed':False}}
    assert not audit_acceptance(audit,.005)['passed']
