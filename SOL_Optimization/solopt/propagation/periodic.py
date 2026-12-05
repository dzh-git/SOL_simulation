"""Outgoing vector angular spectrum on a physical square periodic unit cell.

Fields are physical Cartesian components in a right-handed laboratory frame:
air is above z=0 and positive depth is d=-z. Time dependence is exp(+i*omega*t).
The downward wave is exp[-i*(qx*x+qy*y+beta*d)] with passive n-i*kappa.
No spatial padding, apodization, scalar approximation, or incident-field
renormalization is applied. This is a propagation operator, not a structure
solver; total input E AND H are necessary to separate propagation directions.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c, mu_0
from scipy.signal import czt


def _target_axis(values, name):
    """Validate an increasing, finite uniform observation axis (one point allowed)."""
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
        raise ValueError(f"{name} must be a finite nonempty one-dimensional axis")
    if axis.size > 1:
        differences = np.diff(axis)
        if differences[0] <= 0 or not np.allclose(
                differences, differences[0], rtol=1e-10, atol=abs(differences[0])*1e-12):
            raise ValueError(f"{name} must be strictly increasing and uniform")
    return axis


class PeriodicPropagator:
    """Separate total E/H and propagate only the outgoing downward field.

    Parameters use SI units. E and H have shape (3, Ny, Nx), on cell centers
    x_i=(i+.5)*period_m/Nx-period_m/2 (likewise y). A scalar isotropic,
    nonmagnetic homogeneous substrate with positive real n and nonpositive
    imaginary n is required. The original inputs are not modified.

    Diagnostics classify propagating orders against the real-n light cone;
    for lossy media this is a diagnostic classification, not a strict modal
    propagating/evanescent distinction. Near-grazing |beta/k|<1e-8 orders are
    explicitly discarded from both directions rather than divided by zero.
    E2 diagnostics are spectral tangential-field norms, NOT power ratios.
    """

    def __init__(self, E, H, period_m, wavelength_m, substrate_index):
        E = np.asarray(E, dtype=np.complex128)
        H = np.asarray(H, dtype=np.complex128)
        if E.shape != H.shape or E.ndim != 3 or E.shape[0] != 3 or min(E.shape[1:]) < 2:
            raise ValueError("E and H must share shape (3, Ny, Nx), Ny,Nx >= 2")
        if not np.isfinite(E).all() or not np.isfinite(H).all():
            raise ValueError("E and H must contain finite complex values")
        self.period_m = float(period_m)
        self.wavelength_m = float(wavelength_m)
        self.substrate_index = complex(substrate_index)
        if not np.isfinite(self.period_m) or self.period_m <= 0:
            raise ValueError("period_m must be positive and finite")
        if not np.isfinite(self.wavelength_m) or self.wavelength_m <= 0:
            raise ValueError("wavelength_m must be positive and finite")
        if (not np.isfinite(self.substrate_index)
                or self.substrate_index.real <= 0 or self.substrate_index.imag > 0):
            raise ValueError("substrate_index must be passive n-i*kappa with n>0, kappa>=0")
        self.ny, self.nx = E.shape[1:]
        self.x_m = (np.arange(self.nx)+.5)*self.period_m/self.nx-self.period_m/2
        self.y_m = (np.arange(self.ny)+.5)*self.period_m/self.ny-self.period_m/2
        qx = -2*np.pi*np.fft.fftfreq(self.nx, d=self.period_m/self.nx)
        qy = -2*np.pi*np.fft.fftfreq(self.ny, d=self.period_m/self.ny)
        self.qx, self.qy = np.meshgrid(qx, qy, indexing="xy")
        self.k = 2*np.pi*self.substrate_index/self.wavelength_m
        self.omega_mu = 2*np.pi*c/self.wavelength_m*mu_0
        self.beta = np.sqrt(self.k*self.k-self.qx*self.qx-self.qy*self.qy+0j)
        self.beta = np.where(self.beta.imag > 0, -self.beta, self.beta)
        grazing = np.abs(self.beta) < abs(self.k)*1e-8
        inverse_beta = np.zeros_like(self.beta)
        np.divide(1., self.beta, out=inverse_beta, where=~grazing)
        self._inverse_beta = inverse_beta
        # Coefficients reference the FIRST cell center, not an integer-centered
        # grid. This avoids an unnoticed half-pixel phase in odd/even FFTs.
        normalization = self.nx*self.ny
        ef = np.fft.fft2(E, axes=(-2, -1))/normalization
        hf = np.fft.fft2(H, axes=(-2, -1))/normalization
        hx_equivalent, hy_equivalent = hf[1], -hf[0]
        dot = self.qx*hx_equivalent+self.qy*hy_equivalent
        upward_equivalent = self.omega_mu*inverse_beta*np.array([
            hx_equivalent-self.qx*dot/(self.k*self.k),
            hy_equivalent-self.qy*dot/(self.k*self.k)])
        downward = (ef[:2]-upward_equivalent)/2
        upward = (ef[:2]+upward_equivalent)/2
        downward[:, grazing] = 0.
        upward[:, grazing] = 0.
        self._downward = downward
        propagating = (self.qx*self.qx+self.qy*self.qy < self.k.real**2) & ~grazing
        up_norm = float(np.sum(abs(upward[:, propagating])**2))
        down_norm = float(np.sum(abs(downward[:, propagating])**2))
        total_norm = float(np.sum(abs(ef[:2])**2))
        ez_consistent = (self.qx*(downward[0]-upward[0])
                         + self.qy*(downward[1]-upward[1]))*inverse_beta
        consistency_norm = float(np.linalg.norm(ef[2]-ez_consistent))
        e_norm = float(np.linalg.norm(ef))
        hz_consistent = (self.qx*ef[1]-self.qy*ef[0])/self.omega_mu
        h_consistency_norm = float(np.linalg.norm(hf[2]-hz_consistent))
        h_norm = float(np.linalg.norm(hf))
        self.diagnostics = {
            "upward_propagating_E2_fraction": up_norm/(up_norm+down_norm) if up_norm+down_norm else 0.,
            "discarded_grazing_E2_fraction": float(np.sum(abs(ef[:2, grazing])**2))/total_norm if total_norm else 0.,
            "grazing_count": int(np.count_nonzero(grazing)),
            "input_longitudinal_E_relative_residual": consistency_norm/e_norm if e_norm else 0.,
            "input_longitudinal_H_relative_residual": h_consistency_norm/h_norm if h_norm else 0.,
            "propagating_diagnostic_light_cone": "real(substrate_index)*k0",
            "direction": "outgoing_downward_only",
            "time_convention": "exp(+i omega t)",
            "source_grid": "cell_centers",
        }

    def _zoom(self, spectrum, x, y):
        """Evaluate a Fourier series by two separable unit-circle CZTs.

        Temporary transforms scale as source_y*target_x (and the source FFT),
        never source_pixels*target_pixels. Frequency sorting allows CZT's
        consecutive integer-index polynomial to represent signed FFT orders.
        """
        ordered = np.fft.fftshift(spectrum, axes=(-2, -1))
        ux = (x-self.x_m[0])/self.period_m
        uy = (y-self.y_m[0])/self.period_m
        stepx = ux[1]-ux[0] if len(ux) > 1 else 0.
        stepy = uy[1]-uy[0] if len(uy) > 1 else 0.
        result = czt(ordered, m=len(x), w=np.exp(2j*np.pi*stepx),
                     a=np.exp(-2j*np.pi*ux[0]), axis=-1)
        first_x_order = -(self.nx//2)
        result *= np.exp(2j*np.pi*first_x_order*ux)[None, None, :]
        result = czt(result, m=len(y), w=np.exp(2j*np.pi*stepy),
                     a=np.exp(-2j*np.pi*uy[0]), axis=-2)
        first_y_order = -(self.ny//2)
        result *= np.exp(2j*np.pi*first_y_order*uy)[None, :, None]
        return result

    def fields(self, depth_m, x_m=None, y_m=None):
        """Return physical (E,H) at EXTRA downward distance from extraction.

        Omit both axes for the original periodic cell-center grid. Supply both
        finite uniform target axes for a smaller CZT-evaluated ROI; one-point
        axes are supported. Negative depth is forbidden because it amplifies
        outgoing evanescent fields. The optical target depth from z=0 must be
        converted by the caller to target_depth-extraction_depth.
        """
        depth = float(depth_m)
        if not np.isfinite(depth) or depth < 0:
            raise ValueError("depth_m must be finite and nonnegative")
        if (x_m is None) != (y_m is None):
            raise ValueError("supply both target axes or neither")
        x = _target_axis(x_m, "x_m") if x_m is not None else None
        y = _target_axis(y_m, "y_m") if y_m is not None else None
        ex, ey = self._downward*np.exp(-1j*self.beta*depth)
        ez = (self.qx*ex+self.qy*ey)*self._inverse_beta
        electric = np.array([ex, ey, ez])
        magnetic = np.array([self.qy*ez+self.beta*ey,
                             -self.beta*ex-self.qx*ez,
                             self.qx*ey-self.qy*ex])/self.omega_mu
        if x is None:
            normalization = self.nx*self.ny
            return (np.fft.ifft2(electric, axes=(-2, -1))*normalization,
                    np.fft.ifft2(magnetic, axes=(-2, -1))*normalization)
        return self._zoom(electric, x, y), self._zoom(magnetic, x, y)
