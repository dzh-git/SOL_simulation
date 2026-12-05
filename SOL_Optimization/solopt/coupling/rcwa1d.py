"""Independent lossless 1D Fourier-modal diagnostic, never COMSOL data.

This is a single z-invariant patterned layer between homogeneous halfspaces,
at normal incidence. It is not a 3D radial SOL model or production backend.
The physical Cartesian convention is exp(+i omega t), exp(-i q x), and a
downward wave exp(-i beta depth). The relief occupies 0 < z < height.

TE solves for Ey; TM solves for F=-Z0*Hy with Li's inverse-permittivity rule.
Writing Q=q/k0, C=[epsilon], A=[1/epsilon], the eigenproblems are
    TE: (C-Q^2) W = W beta_norm^2,   V=W beta_norm
    TM: A^-1 (I-Q C^-1 Q) W = W beta_norm^2, V=A W beta_norm.
Tangential (E, signed Z0 H)=(W,V) for TE, and (V,W) for TM.
Down modes are referenced to the top face; up modes to the bottom face.
Only decaying propagation factors enter the 2N boundary solve; no transfer
matrix with exponentially growing evanescent factors is constructed.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eig, solve
from scipy.constants import physical_constants

from ..geometry.coding import merged_rings

Z0 = physical_constants['characteristic impedance of vacuum'][0]


def _outgoing_root(values):
    """Positive real propagation; negative imaginary evanescent propagation."""
    values = np.asarray(values, complex)
    if np.max(abs(values.imag)) > 1e-8*max(1., float(np.max(abs(values)))):
        raise ValueError('Lossless modal eigenvalues acquired a significant imaginary part')
    roots = np.sqrt(values.real+0j)
    return np.where(roots.imag > 0, -roots, roots)


class RCWA1D:
    """Normal-incidence single-layer reference with SI Cartesian E/H outputs.

    ``harmonics`` is the odd TOTAL number of retained orders, not half-width.
    The centered strip spans [-len(pattern)*cell_width/2,+.../2]; remaining
    period is unchanged void, matching the saved planar COMSOL geometry.
    ``uniform=True`` with any one bit covers the entire period, as in its
    explicit uniform control. Materials must be positive, scalar, lossless.
    """

    def __init__(self, *, period_m, wavelength_m, height_m, incident_index,
                 substrate_index, relief_index, cell_width_m, pattern,
                 polarization, harmonics=41, amplitude=1., uniform=False,
                 void_index=None):
        self.period_m, self.wavelength_m = float(period_m), float(wavelength_m)
        self.height_m, self.cell_width_m = float(height_m), float(cell_width_m)
        if not all(np.isfinite(v) and v > 0 for v in
                   (self.period_m, self.wavelength_m, self.height_m, self.cell_width_m)):
            raise ValueError('All geometry lengths must be positive and finite')
        if not isinstance(harmonics, (int, np.integer)) or harmonics < 1 or harmonics % 2 != 1:
            raise ValueError('harmonics must be a positive odd integer')
        if harmonics > 501:
            raise ValueError('This bounded diagnostic allows at most 501 harmonics')
        if polarization not in ('TE', 'TM'):
            raise ValueError('polarization must be TE or TM')
        if not pattern or set(pattern)-{'0', '1'}:
            raise ValueError('A nonempty binary strip pattern is required')
        if len(pattern)*self.cell_width_m > self.period_m*(1+1e-12):
            raise ValueError('The strip must fit within the stated period')
        indices = np.asarray([incident_index, substrate_index, relief_index,
                              incident_index if void_index is None else void_index], complex)
        if not np.isfinite(indices).all() or np.any(indices.real <= 0) or np.any(indices.imag != 0):
            raise ValueError('This diagnostic requires positive scalar lossless indices')
        self.na, self.ng, self.nr, self.nv = indices.real
        self.amplitude = complex(amplitude)
        if not np.isfinite(self.amplitude) or abs(self.amplitude) == 0:
            raise ValueError('Incident amplitude must be finite and nonzero')
        self.polarization, self.pattern = polarization, pattern
        half = harmonics//2
        self.orders = np.arange(-half, half+1)
        self.k0 = 2*np.pi/self.wavelength_m
        self.q_m = 2*np.pi*self.orders/self.period_m
        q = np.diag(self.q_m/self.k0)
        if uniform and '1' in pattern:
            self.segments = [(-self.period_m/2, self.period_m/2)]
        else:
            origin = -len(pattern)*self.cell_width_m/2
            self.segments = [(a+origin, b+origin) for a, b in merged_rings(pattern, self.cell_width_m)]
        differences = self.orders[:, None]-self.orders[None, :]
        epsilon = self.permittivity_coefficients(differences)
        eta = self.permittivity_coefficients(differences, inverse=True)
        identity = np.eye(harmonics, dtype=complex)
        epsilon_inverse = solve(epsilon, identity, assume_a='her')
        operator = epsilon-q@q if polarization == 'TE' else solve(eta, identity-q@epsilon_inverse@q, assume_a='her')
        eigenvalues, w = eig(operator)
        beta = _outgoing_root(eigenvalues)
        self._w, self._beta, self._epsilon_inverse, self._q = w, beta, epsilon_inverse, q
        if polarization == 'TE':
            self._e_basis, self._h_basis = w, w*beta
        else:
            self._e_basis, self._h_basis = (eta@w)*beta, w
        self.beta_air = self.k0*_outgoing_root(self.na**2-np.diag(q)**2)
        self.beta_substrate = self.k0*_outgoing_root(self.ng**2-np.diag(q)**2)
        if min(np.min(abs(self.beta_air)), np.min(abs(self.beta_substrate))) < self.k0*1e-10:
            raise ValueError('A retained diffraction order is exactly grazing; choose another period')
        ya = self.beta_air/self.k0 if polarization == 'TE' else self.na**2*self.k0/self.beta_air
        yg = self.beta_substrate/self.k0 if polarization == 'TE' else self.ng**2*self.k0/self.beta_substrate
        self._ya, self._yg = ya, yg
        e, h = self._e_basis, self._h_basis
        phase = np.exp(-1j*self.k0*beta*self.height_m)
        ex, hx = e*phase, h*phase
        matrix = np.block([[h+ya[:, None]*e, -hx+ya[:, None]*ex],
                           [hx-yg[:, None]*ex, -h-yg[:, None]*e]])
        incident = np.zeros(harmonics, complex)
        incident[half] = self.amplitude*np.exp(1j*self.k0*self.na*self.height_m)
        rhs = np.r_[2*ya*incident, np.zeros(harmonics)]
        amplitudes = solve(matrix, rhs)
        self._a, self._b = amplitudes[:harmonics], amplitudes[harmonics:]
        self.incident = incident
        self.reflected = e@self._a+ex@self._b-incident
        self.transmitted = ex@self._a+e@self._b
        self.boundary_residual = float(np.linalg.norm(matrix@amplitudes-rhs)/np.linalg.norm(rhs))
        denominator = self.na*abs(self.amplitude)**2
        self.reflected_power_by_order = ya.real*abs(self.reflected)**2/denominator
        self.transmitted_power_by_order = yg.real*abs(self.transmitted)**2/denominator
        r, t = float(self.reflected_power_by_order.sum()), float(self.transmitted_power_by_order.sum())
        self.power = {'R': r, 'T': t, 'side_flux': 0., 'absorption': 0.,
                      'closed_balance': r+t-1.,
                      'side_flux_source': 'exact cancellation of paired periodic faces',
                      'absorption_source': 'exact analytic zero for configured lossless materials',
                      'incident_W_per_m': self.na*abs(self.amplitude)**2*self.period_m/(2*Z0)}

    @classmethod
    def from_task(cls, task, polarization, harmonics):
        """Build the same centered periodic strip described by a saved task."""
        cfg, pattern = task['config'], task['pattern']
        settings = cfg['comsol']
        if task['kind'] not in ('planar', 'planar_periodic') or settings.get('strip_boundary') != 'periodic_supercell':
            raise ValueError('RCWA comparison requires a saved periodic planar strip task')
        physics, geometry = cfg['physics'], cfg['geometry']
        dr = geometry['cell_width_nm']*1e-9
        width = max(len(pattern), settings.get('supercell_cells', len(pattern)))*dr+2*settings['guard_nm']*1e-9
        return cls(period_m=width, wavelength_m=physics['wavelength_nm']*1e-9,
                   height_m=geometry['ring_height_nm']*1e-9,
                   incident_index=physics['incident_n'],
                   substrate_index=complex(physics['substrate_n'], -physics['substrate_kappa']),
                   relief_index=complex(physics['ring_n'], -physics['ring_kappa']),
                   cell_width_m=dr, pattern=pattern, polarization=polarization,
                   harmonics=harmonics, amplitude=physics['amplitude_V_per_m'],
                   uniform=task.get('uniform', False))

    def permittivity_coefficients(self, orders, inverse=False):
        """Exact piecewise-constant Fourier integrals, including both guards."""
        orders = np.asarray(orders)
        if not np.isfinite(orders).all() or np.any(orders != np.round(orders)):
            raise ValueError('Fourier orders must be finite integers')
        void = self.nv**-2 if inverse else self.nv**2
        relief = self.nr**-2 if inverse else self.nr**2
        coefficients = np.asarray((orders == 0)*void, complex)
        for a, b in self.segments:
            fraction = (b-a)/self.period_m
            coefficients = coefficients+(relief-void)*fraction*np.sinc(orders*fraction)*np.exp(
                1j*2*np.pi*orders*((a+b)/2)/self.period_m)
        return coefficients

    def order_fields(self, z_m):
        """All six physical Fourier E/H coefficients at a scalar physical z."""
        z = float(z_m)
        if not np.isfinite(z):
            raise ValueError('Observation z must be finite')
        n = len(self.orders)
        e, h = np.zeros((3, n), complex), np.zeros((3, n), complex)
        if z <= 0:
            tangential_e = self.transmitted*np.exp(1j*self.beta_substrate*z)
            signed_h = self._yg*tangential_e
            q_over_eps = self.q_m/(self.k0*self.ng**2)
        elif z >= self.height_m:
            dz = z-self.height_m
            # Only order zero is incident. Evaluating unused incoming
            # evanescent factors can overflow even though their amplitudes0.
            down = np.zeros(n, complex)
            active = self.incident != 0
            down[active] = self.incident[active]*np.exp(1j*self.beta_air[active]*dz)
            up = self.reflected*np.exp(-1j*self.beta_air*dz)
            tangential_e, signed_h = down+up, self._ya*(down-up)
            q_over_eps = self.q_m/(self.k0*self.na**2)
        else:
            u = self.height_m-z
            down = self._a*np.exp(-1j*self.k0*self._beta*u)
            up = self._b*np.exp(-1j*self.k0*self._beta*(self.height_m-u))
            tangential_e, signed_h = self._e_basis@(down+up), self._h_basis@(down-up)
            q_over_eps = None
        if self.polarization == 'TE':
            e[1], h[0], h[2] = tangential_e, signed_h/Z0, self.q_m/self.k0*tangential_e/Z0
        else:
            e[0], h[1] = tangential_e, -signed_h/Z0
            e[2] = self._epsilon_inverse@self._q@signed_h if q_over_eps is None else q_over_eps*signed_h
        return {'orders': self.orders.copy(), 'q_m': self.q_m.copy(), 'E': e, 'H': h}

    def fields(self, x_m, z_m):
        """Evaluate physical Cartesian complex E/H without spatial gridding."""
        x = np.asarray(x_m, float)
        if x.ndim != 1 or not x.size or not np.isfinite(x).all():
            raise ValueError('x_m must be a finite, nonempty 1D array')
        coefficients = self.order_fields(z_m)
        basis = np.exp(-1j*self.q_m[:, None]*x[None, :])
        return coefficients['E']@basis, coefficients['H']@basis
