"""Binary radial heuristic from positive geometric optical-path compensation.

This constructs an initial code, not a COMSOL prediction or a focus claim.
The square unit cell cuts the rings at its boundary; the final radial cell is
truncated at the square corner and is evaluated at its actual midpoint.
"""
from __future__ import annotations

import numpy as np


def fresnel_pattern(period_m, cell_width_m, wavelength_m, substrate_index,
                    focal_depth_m, phase_offset=0, threshold=0):
    """Return a corner-reaching radial binary seed as a string.

    With exp(+i*omega*t) and downward exp(-i*k*d), the geometric compensation
    is +k*(sqrt(r^2+f^2)-f). Bit 1 means cos(compensation+phase_offset)>=threshold.
    A nonzero phase_offset helps distinguish this sign from its conjugate;
    cos(phi) alone is even. k uses real(n), while passive loss is validated.
    The binary mask does not prescribe the actual relief transmission phase.
    """
    dimensions = np.asarray([period_m, cell_width_m, wavelength_m, focal_depth_m], dtype=float)
    index = complex(substrate_index)
    if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError("period, cell width, wavelength and focal depth must be finite and positive")
    if not np.isfinite(index) or index.real <= 0 or index.imag > 0:
        raise ValueError("substrate_index must be passive n-i*kappa with n>0")
    phase_offset, threshold = float(phase_offset), float(threshold)
    if not np.isfinite(phase_offset) or not np.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("phase_offset must be finite; threshold must be finite in [-1, 1]")
    period, width, wavelength, depth = dimensions
    radius = period/np.sqrt(2.)
    count = int(np.ceil(radius/width))
    lower = np.arange(count)*width
    upper = np.minimum(lower+width, radius)
    radial_centers = (lower+upper)/2
    # Stable path difference avoids cancellation when depth is very large.
    path_difference = radial_centers**2/(np.hypot(radial_centers, depth)+depth)
    phase = 2*np.pi*index.real/wavelength*path_difference+phase_offset
    return "".join(np.where(np.cos(phase) >= threshold, "1", "0"))
