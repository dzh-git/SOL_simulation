"""Safety/real-format parsing for the bounded mesh-only diagnostic."""
import numpy as np
import pytest


def config():
    from solopt.configuration import load_config
    return load_config('configs/depth_disk_500nm_lowmem.json')


def test_sweep_source_remeshing_property_is_not_set_for_cad_geometry():
    from tools.check_fixed_mesh_preflight import sweep_controls
    cad = sweep_controls('geom/geom1')
    assert 'remeshsourceface' not in cad
    assert cad['smoothcontrol'] == 'off'
    imported = sweep_controls('')
    assert imported['remeshsourceface'] == 'off'
    assert 'smoothcontrol' not in imported


@pytest.mark.parametrize('section,key,value', [('comsol', 'reference3d_order', 3),
    ('geometry', 'period_um', .3), ('resources', 'max_worker_rss_gb', 6.),
    ('resources', 'reserve_ram_gb', 1.), ('comsol', 'reference3d_excitation', 'scattered_legacy')])
def test_preflight_rejects_out_of_scope_physics_or_resources(section, key, value):
    from tools.check_fixed_mesh_preflight import validate_config
    c = config(); c[section][key] = value
    with pytest.raises(ValueError): validate_config(c, 500)


def native_fixture(points, blocks):
    lines = ['0 1', f'{len(points)} # number of mesh vertices', '# Mesh vertex coordinates']
    lines += [' '.join(map(str, point)) for point in points]
    lines += [f'{len(blocks)} # number of element types']
    for kind, cells in blocks.items():
        lines += [f'{len(kind)} {kind} # type name', f'{len(cells[0])} # number of vertices per element',
                  f'{len(cells)} # number of elements', '# Elements']
        lines += [' '.join(map(str, row)) for row in cells]
        lines += [f'{len(cells)} # number of geometric entity indices', '# Geometric entity indices']
        lines += ['1']*len(cells)
    return '\n'.join(lines)


def test_native_quadratic_upper_parser_keeps_edge_nodes_and_skips_lower_cells(tmp_path):
    from tools.check_fixed_mesh_preflight import read_native_upper
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)*1e-8
    edges = [(0,1), (0,2), (1,2), (0,3), (1,3), (2,3)]
    points = np.vstack([corners, [(corners[i]+corners[j])/2 for i,j in edges],
                        [[0,0,-1e-8], [1e-8,0,-1e-8], [0,1e-8,-1e-8]]])
    text = native_fixture(points, {'tet2': [list(range(10))], 'prism': [[0,1,2,10,11,12]]})
    path = tmp_path/'quadratic.mphtxt'; path.write_text(text)
    snapshot, info = read_native_upper(path, z_min_m=0.)
    assert snapshot.points_m.shape == (10,3)
    assert info['upper_elements'] == {'tet2': 1}
    assert info['quadratic_tetrahedra'] == 1


def test_native_parser_refuses_corner_only_as_second_order_evidence(tmp_path):
    from tools.check_fixed_mesh_preflight import read_native_upper
    path = tmp_path/'linear.mphtxt'
    path.write_text(native_fixture([[0,0,0],[1e-8,0,0],[0,1e-8,0],[0,0,1e-8]], {'tet': [[0,1,2,3]]}))
    with pytest.raises(ValueError, match='quadratic'):
        read_native_upper(path, z_min_m=0.)
