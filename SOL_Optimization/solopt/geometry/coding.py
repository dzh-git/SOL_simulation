"""Geometry definitions independent of any numerical field approximation."""
import math
import numpy as np


def cell_count(period_m, cell_width_m):
    if period_m <= 0 or cell_width_m <= 0:
        raise ValueError('Lengths must be positive')
    return math.ceil(period_m/(math.sqrt(2)*cell_width_m))


def merged_rings(pattern, cell_width_m, period_m=None):
    if not pattern or set(pattern)-{'0', '1'} or cell_width_m <= 0:
        raise ValueError('A nonempty binary pattern and positive cell width are required')
    limit = len(pattern)*cell_width_m if period_m is None else period_m/math.sqrt(2)
    output, start = [], None
    for i, bit in enumerate(pattern+'0'):
        if bit == '1' and start is None:
            start = i*cell_width_m
        elif bit == '0' and start is not None:
            if start < limit:
                output.append((start, min(i*cell_width_m, limit)))
            start = None
    return output


def pattern_indices(x_m, y_m, period_m, cell_width_m):
    """Wrap to the nearest identical cell, retaining the square corner cells."""
    x = (np.asarray(x_m)+period_m/2) % period_m-period_m/2
    y = (np.asarray(y_m)+period_m/2) % period_m-period_m/2
    ratio = np.hypot(x, y)/cell_width_m
    # A translated periodic seam must choose the same half-open radial cell.
    # Tolerance is a few floating-point ulps, far below any physical length.
    ratio += 32*np.finfo(float).eps*np.maximum(1., ratio)
    return np.minimum(np.floor(ratio).astype(int),
                      cell_count(period_m, cell_width_m)-1)


def windows(pattern, half_width, exterior='0'):
    """Radial code windows. This is not a periodic seam scattering model."""
    if exterior not in ('0', '1'):
        raise ValueError('Exterior code must be explicit')
    padded = exterior*half_width+pattern+exterior*half_width
    return [padded[i:i+2*half_width+1] for i in range(len(pattern))]
