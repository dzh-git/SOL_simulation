"""Seed tests catch wrong corner count and optical-path compensation sign."""
import numpy as np
import pytest

import solopt.initialization.fresnel as fresnel


def test_square_corner_cell_count_and_positive_path_compensation_with_offset():
    period, dr, wavelength, n, depth = 2e-6, 100e-9, 405e-9, 2.544217266837, 3e-6
    offset = .73
    count = int(np.ceil(period/np.sqrt(2)/dr))
    rlo = np.arange(count)*dr
    rhi = np.minimum(rlo+dr, period/np.sqrt(2))
    r = (rlo+rhi)/2
    phase = 2*np.pi*n/wavelength*(np.hypot(r, depth)-depth)
    expected = "".join("1" if v >= .1 else "0" for v in np.cos(phase+offset))
    wrong_sign = "".join("1" if v >= .1 else "0" for v in np.cos(-phase+offset))
    assert expected != wrong_sign
    result = fresnel.fresnel_pattern(period, dr, wavelength, n, depth, offset, .1)
    assert result == expected and len(result) == count


def test_production_square_has_1132_bits_and_partial_last_cell():
    pattern = fresnel.fresnel_pattern(160e-6, 100e-9, 405e-9, 2.544217266837, 350e-6)
    assert len(pattern) == 1132 and set(pattern) <= {"0", "1"}


@pytest.mark.parametrize("changes", [{"period_m": 0.}, {"focal_depth_m": -1.},
                                    {"substrate_index": 1.+.1j}, {"threshold": 1.1},
                                    {"phase_offset": np.nan}])
def test_invalid_fresnel_parameters_are_rejected(changes):
    params = dict(period_m=2e-6, cell_width_m=100e-9, wavelength_m=405e-9,
                  substrate_index=2.5, focal_depth_m=3e-6)
    params.update(changes)
    with pytest.raises(ValueError):
        fresnel.fresnel_pattern(**params)
