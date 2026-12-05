"""Net downward Maxwell power and circle/pixel intersection quadrature.

Cartesian coordinates are right-handed with downward direction -z. No local
negative flux is clipped. Circular area weights exactly integrate a piecewise
constant cell-centered flux; they remove geometric mask bias, not field
discretization error. Target-grid convergence is still required.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy.integrate import quad


def _fields(E, H):
    """Validate finite complex fields with component axis first."""
    E, H = np.asarray(E), np.asarray(H)
    if E.shape != H.shape or E.ndim < 1 or E.shape[0] != 3:
        raise ValueError("E and H must have matching shapes with first dimension 3")
    if not np.isfinite(E).all() or not np.isfinite(H).all():
        raise ValueError("E and H must be finite")
    return E, H


def _axis(values, name):
    """Return validated uniform cell centers and their full pixel width."""
    centers = np.asarray(values, dtype=float)
    if centers.ndim != 1 or centers.size < 2 or not np.isfinite(centers).all():
        raise ValueError(f"{name} needs at least two finite cell centers")
    spacing = np.diff(centers)
    if spacing[0] <= 0 or not np.allclose(spacing, spacing[0], rtol=1e-10, atol=spacing[0]*1e-12):
        raise ValueError(f"{name} must be strictly increasing and uniform")
    return centers, float(spacing[0])


def downward_poynting(E, H):
    """Return -.5*Re(Ex*Hy.conj()-Ey*Hx.conj()), in W/m^2."""
    E, H = _fields(E, H)
    return -.5*np.real(E[0]*np.conj(H[1])-E[1]*np.conj(H[0]))


@lru_cache(maxsize=32)
def _cached_disk_weights(x_tuple, y_tuple, radius):
    """Integrate only boundary pixels, in radius-scaled coordinates for accuracy."""
    x, dx = _axis(x_tuple, "x_m")
    y, dy = _axis(y_tuple, "y_m")
    # Broadcast bounds instead of constructing per-pixel Python objects.
    xl = np.broadcast_to(((x-dx/2)/radius)[None, :], (len(y), len(x)))
    xh = np.broadcast_to(((x+dx/2)/radius)[None, :], xl.shape)
    yl = np.broadcast_to(((y-dy/2)/radius)[:, None], xl.shape)
    yh = np.broadcast_to(((y+dy/2)/radius)[:, None], xl.shape)
    furthest2 = np.maximum(xl*xl, xh*xh)+np.maximum(yl*yl, yh*yh)
    nearest_x = np.maximum(np.maximum(xl, -xh), 0.)
    nearest_y = np.maximum(np.maximum(yl, -yh), 0.)
    nearest2 = nearest_x**2+nearest_y**2
    weights = np.zeros(xl.shape, dtype=float)
    full = furthest2 <= 1.
    weights[full] = dx*dy
    partial = ~full & (nearest2 < 1.)
    for iy, ix in zip(*np.nonzero(partial)):
        left, right = max(-1., xl[iy, ix]), min(1., xh[iy, ix])
        bottom, top = yl[iy, ix], yh[iy, ix]

        def vertical_length(abscissa):
            cap = np.sqrt(max(0., 1.-abscissa*abscissa))
            return max(0., min(top, cap)-max(bottom, -cap))

        breakpoints = []
        for ordinate in (bottom, top):
            if abs(ordinate) < 1.:
                crossing = np.sqrt(1.-ordinate*ordinate)
                breakpoints.extend(v for v in (-crossing, crossing) if left < v < right)
        area, _ = quad(vertical_length, left, right, points=sorted(set(breakpoints)),
                       epsabs=1e-13, epsrel=2e-12, limit=100)
        weights[iy, ix] = np.clip(area*radius*radius, 0., dx*dy)
    weights.setflags(write=False)
    return weights


def disk_weights(x_m, y_m, radius_m):
    """Return cached, read-only exact circle/pixel overlap areas in m^2.

    The circle is centered at x=y=0. Axes specify pixel CENTERS on uniform,
    increasing grids. Each pixel extends half a spacing beyond its center.
    Grids may partially cover the circle; disk_powers requires full coverage.
    """
    x, _ = _axis(x_m, "x_m")
    y, _ = _axis(y_m, "y_m")
    radius = float(radius_m)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius_m must be finite and positive")
    return _cached_disk_weights(tuple(x), tuple(y), radius)


def disk_powers(E, H, x_m, y_m, radii_m, incident_power_W):
    """Return radii_m, powers_W, eta lists and the FIXED incident_power_W.

    The denominator is supplied by the illumination definition and must not
    depend on a candidate's transmitted power. Every requested disk must fit
    inside the full target pixel extent. Fields are piecewise constant per
    target pixel; refine the ROI grid to converge the physical integral.
    """
    x, dx = _axis(x_m, "x_m")
    y, dy = _axis(y_m, "y_m")
    E, H = _fields(E, H)
    if E.shape != (3, len(y), len(x)):
        raise ValueError("fields must match the target grid shape (3, Ny, Nx)")
    pin = float(incident_power_W)
    if not np.isfinite(pin) or pin <= 0:
        raise ValueError("incident_power_W must be finite and positive")
    radii = np.asarray(radii_m, dtype=float)
    if radii.ndim != 1 or not radii.size or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("radii_m must be a finite nonempty positive one-dimensional sequence")
    largest = np.max(radii)
    tolerance = max(largest, dx, dy)*1e-12
    if (x[0]-dx/2 > -largest+tolerance or x[-1]+dx/2 < largest-tolerance
            or y[0]-dy/2 > -largest+tolerance or y[-1]+dy/2 < largest-tolerance):
        raise ValueError("target pixel extent does not cover every requested disk")
    flux = downward_poynting(E, H)
    powers = [float(np.sum(flux*disk_weights(x, y, radius))) for radius in radii]
    return {"radii_m": radii.tolist(), "powers_W": powers,
            "eta": [value/pin for value in powers], "incident_power_W": pin}


def periodic_plane_power(E, H, period_m):
    """Integrate net downward W over one square unit cell, full pixel weights."""
    flux = downward_poynting(E, H)
    period = float(period_m)
    if flux.ndim != 2 or not flux.size:
        raise ValueError("periodic fields must have shape (3, Ny, Nx)")
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period_m must be finite and positive")
    return float(np.sum(flux)*(period*period/flux.size))
