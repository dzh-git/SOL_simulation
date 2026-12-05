"""Pure-array audit of prescribed normal incidence, independent of net balance.

Inputs are complex *total*, physical Cartesian E/H on a complete periodic
cell-centred plane in homogeneous, isotropic, nonmagnetic, lossless incident
air. Time is exp(+i omega t); physical z increases upwards. A downward normal
incident field is E0 exp(+i k_air z). No fitted amplitude or phase is applied.

The directional Fourier decomposition is shared with the tested diagnostic
operator. This module neither imports mph nor starts or changes a model.
"""
import numpy as np
from scipy.constants import c, mu_0

from ..propagation.diagnostics import modal_plane


def _pairs(values):
    return [[float(v.real), float(v.imag)] for v in np.asarray(values).ravel()]


def incident_audit(E, H, period_m, wavelength_m, incident_index, physical_z_m,
                   amplitude=1., polarization='TM', tolerance=.005):
    """Measure incoming illumination and reflected flux against prescribed E0.

    ``(3,Ny,Nx)`` arrays describe a 3D cell with x-polarized normal incidence.
    ``(3,Nx)`` arrays describe a y-invariant 2D strip: physical TE is Ey and TM
    is Ex, after the native COMSOL-to-physical component rotation. The latter
    are embedded in two identical rows solely for Fourier separation. Their
    reported power is W/m; 3D power is W. Both use the actual full period.

    Nonzero incoming field fractions are vector spectral RMS E divided by
    prescribed |E0|, not power fractions or pointwise component errors. All
    nonzero orders, including evanescent orders at this plane, enter the
    incoming-field gate. Near-grazing fields whose directional split is
    singular or limited by roundoff are separately reported and must be small.
    Reflected power includes every *propagating* upward
    order with its actual normal Poynting weight. It is divided by prescribed
    incident power, never inferred by subtracting net flux from assumed Pin.

    A passing source audit alone is not an energy, field-accuracy, locality,
    focus or production gate. Retain side flux, absorption and closed balance
    independently. Caller is responsible for an air plane and resolved grid.
    """
    E, H = np.asarray(E), np.asarray(H)
    if E.shape != H.shape or E.ndim not in (2, 3) or E.shape[0] != 3 or min(E.shape[1:]) < 2:
        raise ValueError('E/H must share Cartesian shape(3,Nx) or(3,Ny,Nx), with Nx,Ny>=2')
    if not np.isfinite(E).all() or not np.isfinite(H).all():
        raise ValueError('Finite total complex E/H required')
    if not all(np.isfinite(v) and v > 0 for v in (period_m, wavelength_m)):
        raise ValueError('Positive finite period and wavelength required')
    index = complex(incident_index)
    if not np.isfinite(index) or index.real <= 0 or index.imag != 0:
        raise ValueError('Positive finite lossless incident index required')
    if not np.isfinite(physical_z_m):
        raise ValueError('A finite physical z coordinate is required')
    amplitude = complex(amplitude)
    if not np.isfinite(amplitude) or abs(amplitude) == 0:
        raise ValueError('Finite nonzero prescribed incident amplitude required')
    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError('Numerical tolerance must be finite and in(0,1)')
    if polarization not in ('TE', 'TM') or (E.ndim == 3 and polarization != 'TM'):
        raise ValueError('Use physical TE/TM for 2D strips and TM(x) for 3D incidence')
    dimension = E.ndim
    if dimension == 2:
        E, H = np.repeat(E[:, None, :], 2, axis=1), np.repeat(H[:, None, :], 2, axis=1)
    mode = modal_plane(E, H, period_m, wavelength_m, index.real)
    iy, ix = mode.index((0, 0))
    axis = 1 if polarization == 'TE' else 0
    ka = 2*np.pi*index.real/wavelength_m
    prescribed = np.zeros(3, complex)
    prescribed[axis] = amplitude
    global_zero = mode.down_E[:, iy, ix]*np.exp(-1j*ka*physical_z_m)
    zero_error = float(np.linalg.norm(global_zero-prescribed)/abs(amplitude))
    incoming_delta = mode.down_E.copy()
    incoming_delta[:, iy, ix] -= prescribed*np.exp(1j*ka*physical_z_m)
    incoming_error = float(np.linalg.norm(incoming_delta)/abs(amplitude))
    nonzero = np.ones_like(mode.propagating)
    nonzero[iy, ix] = False
    all_fraction = float(np.linalg.norm(mode.down_E[:, nonzero])/abs(amplitude))
    propagating_fraction = float(np.linalg.norm(mode.down_E[:, nonzero & mode.propagating])/abs(amplitude))
    # Include a small roundoff margin around modal_plane's singular cut-off:
    # exact grazing can evaluate as |beta/k|~1e-8 on odd floating-point grids.
    grazing = abs(mode.beta) <= ka*1e-7
    grazing_e = float(np.linalg.norm(mode.total_E[:, grazing])/abs(amplitude))
    grazing_h = float(np.linalg.norm(mode.total_H[:, grazing])/(index.real*abs(amplitude)/(c*mu_0)))
    area_or_length = period_m**2 if dimension == 3 else period_m
    prescribed_power = index.real*abs(amplitude)**2/(2*c*mu_0)*area_or_length
    flux = mode.power()
    dimensional_factor = 1. if dimension == 3 else 1./period_m
    incoming_power = flux['downward_propagating_power_W']*dimensional_factor
    reflected_power = flux['upward_propagating_power_W']*dimensional_factor
    power_ratio = incoming_power/prescribed_power
    power_error = abs(power_ratio-1.)
    checks = {'prescribed_complex_incident_field': incoming_error <= tolerance,
              'prescribed_incident_power': power_error <= tolerance,
              'resolved_directional_orders': max(grazing_e, grazing_h) <= tolerance}
    return {'status': 'measured_from_total_E_H', 'passed': bool(all(checks.values())),
            'checks': checks, 'tolerance': float(tolerance), 'dimension': dimension,
            'unit': 'W' if dimension == 3 else 'W/m',
            'physical_z_m': float(physical_z_m), 'incident_polarization_axis': 'xyz'[axis],
            'time_convention': 'exp(+i omega t)', 'incident_phase': 'E0 exp(+i k_air z)',
            'zero_order_global_phase_amplitude_relative': _pairs([global_zero[axis]/amplitude])[0],
            'zero_order_global_phase_E_V_per_m': _pairs(global_zero),
            'prescribed_global_phase_E_V_per_m': _pairs(prescribed),
            'zero_order_fixed_scale_field_error': zero_error,
            'incoming_fixed_scale_field_error': incoming_error,
            'nonzero_incoming_all_order_field_fraction': all_fraction,
            'nonzero_incoming_propagating_field_fraction': propagating_fraction,
            'unresolved_grazing_E_field_fraction': grazing_e,
            'unresolved_grazing_H_field_fraction': grazing_h,
            'unresolved_grazing_beta_over_k_cutoff': 1e-7,
            'nonzero_fraction_definition': 'vector spectral RMS electric field divided by prescribed |E0|',
            'prescribed_incident_power': float(prescribed_power),
            'measured_incoming_propagating_power': float(incoming_power),
            'measured_reflected_propagating_power': float(reflected_power),
            'incoming_power_ratio': float(power_ratio),
            'incoming_power_relative_error': float(power_error),
            'reflection_prescribed_incident_power': float(reflected_power/prescribed_power),
            'scope': 'Incident/reflected modal flux only; side flux, absorption and closed balance remain separate. No production acceptance.'}
