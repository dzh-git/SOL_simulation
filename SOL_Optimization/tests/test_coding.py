import numpy as np


def test_square_has_partial_corner_cell_and_periodic_seams():
    from solopt.geometry.coding import cell_count, merged_rings, pattern_indices
    assert cell_count(160e-6, 100e-9) == 1132
    pattern = '0' * 1131 + '1'
    rings = merged_rings(pattern, 100e-9, 160e-6)
    assert np.isclose(rings[0][1], 160e-6 / np.sqrt(2), atol=1e-16)
    assert np.isclose((rings[0][1]-rings[0][0])*1e9, 37.08498985)
    x = np.array([-80.0, 80.0, 240.0])*1e-6
    assert np.all(pattern_indices(x, np.zeros(3), 160e-6, 100e-9) == 800)


def test_zero_only_removes_overlayer_and_ones_merge():
    from solopt.geometry.coding import merged_rings
    assert merged_rings('000', 1.0) == []
    assert merged_rings('11001', 1.0) == [(0., 2.), (4., 5.)]
