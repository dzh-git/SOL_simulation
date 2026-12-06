"""Integration grids and strict saved-source identity for internal TE export."""
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def module():
    assert importlib.util.find_spec('tools.extract_te_internal') is not None, 'Internal TE extraction tool is missing'
    return importlib.import_module('tools.extract_te_internal')


@pytest.mark.parametrize('nx,nq', [(128, 2), (256, 4)])
def test_quadrature_integrates_axial_cells_and_avoids_material_interfaces(nx, nq):
    grid = module().quadrature_grid(nx, nq)
    x, wx, edges, z, wz = (grid[k] for k in ('x_quad_m', 'weights_x_m', 'z_edges_m', 'z_quad_m', 'weights_z_m'))
    assert x.shape == wx.shape == (nx,)
    assert edges.shape == (129,)
    assert z.shape == wz.shape == (128, nq)
    assert np.all(x > -25e-9) and np.all(x < 25e-9)
    assert np.all(z > edges[:-1, None]) and np.all(z < edges[1:, None])
    np.testing.assert_allclose(wz.sum(axis=1), np.diff(edges), rtol=3e-14, atol=0)
    assert wx.sum() == pytest.approx(50e-9)
    # Test independent polynomial integrals after conditioning lengths to nm.
    assert np.dot(wx / 1e-9, (x / 1e-9) ** 2) == pytest.approx(2 * 25**3 / 3)
    axial = np.sum((wz / 1e-9) * (z / 1e-9) ** 3, axis=1)
    exact = np.diff((edges / 1e-9) ** 4) / 4
    np.testing.assert_allclose(axial, exact, rtol=5e-13, atol=1e-12)


def test_physical_mapping_preserves_complex_six_components():
    native = (np.arange(24).reshape(6, 4) + 1j * np.arange(24, 48).reshape(6, 4))
    physical = module().physical_fields(native)
    np.testing.assert_array_equal(physical, native[[0, 2, 1, 3, 5, 4]] * np.array([1, -1, 1, 1, -1, 1])[:, None])
    assert physical.dtype.kind == 'c'


def test_source_contract_rejects_flat_or_changed_mesh(tmp_path):
    from solopt.configuration import load_config
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/dimensional_strip_reference.json')
    source = {'config_snapshot.json': cfg,
              'task.json': {'config': cfg, 'kind': 'planar', 'pattern': '010', 'uniform': False,
                            'diagnostic_source': {'variant': 'full_field_2d_periodic_ports_all_propagating_modes', 'polarization': 'TE'}},
              'mesh_info.json': {'dimension': 2, 'width_m': 200e-9, 'elements': 2298, 'field_order': 3,
                                 'excitation': 'full_field_2d_periodic_ports_all_propagating_modes'}}
    for name, content in source.items():
        (tmp_path / name).write_text(json.dumps(content), encoding='utf8')
    task, cfg, stats = module().source_contract(tmp_path)
    assert task['pattern'] == '010' and stats['dimension'] == 2
    task['pattern'] = '000'
    (tmp_path / 'task.json').write_text(json.dumps(task), encoding='utf8')
    with pytest.raises(ValueError, match='010'):
        module().source_contract(tmp_path)
    task['pattern'] = '010'
    (tmp_path / 'task.json').write_text(json.dumps(task), encoding='utf8')
    stats['width_m'] = 250e-9
    (tmp_path / 'mesh_info.json').write_text(json.dumps(stats), encoding='utf8')
    with pytest.raises(ValueError, match='200'):
        module().source_contract(tmp_path)
