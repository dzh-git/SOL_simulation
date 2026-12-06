"""Synthetic mesh tests only; these arrays are not COMSOL results."""
import numpy as np
import pytest

from solopt.comsol_backend.mesh_identity import MeshSnapshot, compare_meshes, upper_submesh


def tetra_pair():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                       [0., 0., 1.], [1., 1., 1.]]) * 1e-8
    return MeshSnapshot(points, {'tet': np.array([[0, 1, 2, 3], [1, 2, 3, 4]])})


def test_identity_ignores_global_node_and_element_numbers_and_tet_orientation():
    original = tetra_pair()
    permutation = np.array([4, 2, 0, 3, 1])
    inverse = np.argsort(permutation)
    changed = MeshSnapshot(original.points_m[permutation],
                           {'tet': inverse[original.elements['tet'][::-1, ::-1]]})
    result = compare_meshes(original, changed)
    assert result['identical']
    assert result['max_node_distance_m'] == 0.


def test_moved_physical_node_fails_even_if_global_ids_are_unchanged():
    a = tetra_pair()
    points = a.points_m.copy()
    points[3, 2] += 1e-10
    result = compare_meshes(a, MeshSnapshot(points, a.elements))
    assert not result['identical']
    assert result['reason'] == 'node_coordinates'


def test_absolute_coordinate_tolerance_does_not_use_quantization_bins():
    a = tetra_pair()
    points = a.points_m.copy()
    points[0, 0] -= .6e-15
    assert compare_meshes(a, MeshSnapshot(points, a.elements), tolerance_m=1e-15)['identical']


def test_element_connectivity_and_multiplicity_are_checked():
    a = tetra_pair()
    changed = np.array([[0, 1, 2, 4], [1, 2, 3, 4]])
    assert compare_meshes(a, MeshSnapshot(a.points_m, {'tet': changed}))['reason'] == 'element_topology'
    duplicate = np.vstack([a.elements['tet'], a.elements['tet'][0]])
    assert not compare_meshes(a, MeshSnapshot(a.points_m, {'tet': duplicate}))['identical']


def test_hex_edge_graph_prevents_unordered_node_set_false_positive():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                       [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], float) * 1e-8
    a = MeshSnapshot(points, {'hex': np.arange(8)[None, :]})
    twisted = np.array([[1, 0, 2, 3, 4, 5, 6, 7]])
    assert not compare_meshes(a, MeshSnapshot(points, {'hex': twisted}))['identical']
    # A real reflection is a local renumbering of the same physical cell graph.
    reflected = np.array([[1, 0, 3, 2, 5, 4, 7, 6]])
    assert compare_meshes(a, MeshSnapshot(points, {'hex': reflected}))['identical']


def test_quadratic_tet_checks_edge_node_assignment_and_physical_node_motion():
    corners = tetra_pair().points_m[:4]
    edges = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    points = np.vstack([corners, [(corners[i] + corners[j]) / 2 for i, j in edges]])
    a = MeshSnapshot(points, {'tet2': np.arange(10)[None, :]})
    swapped = np.arange(10); swapped[[4, 5]] = swapped[[5, 4]]
    assert not compare_meshes(a, MeshSnapshot(points, {'tet2': swapped[None, :]}))['identical']
    points[4, 0] += 1e-10
    assert not compare_meshes(a, MeshSnapshot(points, a.elements))['identical']


def test_quadratic_tet_valid_local_permutation_is_accepted():
    corners = tetra_pair().points_m[:4]
    edges = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    points = np.vstack([corners, [(corners[i] + corners[j]) / 2 for i, j in edges]])
    a = MeshSnapshot(points, {'tet2': np.arange(10)[None, :]})
    # Exchange corners 0/1 and the corresponding edge nodes 5/6 and 7/8.
    permutation = np.array([[1, 0, 2, 3, 4, 6, 5, 8, 7, 9]])
    assert compare_meshes(a, MeshSnapshot(points, {'tet2': permutation}))['identical']


def test_quadratic_quad_preserves_center_and_edge_node_roles():
    # COMSOL order: four corners, bottom/left mids, center, right/top mids.
    points = np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],
                       [.5,0,0],[0,.5,0],[.5,.5,0],[1,.5,0],[.5,1,0]])*1e-8
    a = MeshSnapshot(points, {'quad2': np.arange(9)[None,:]})
    reflected = np.array([[1,0,3,2,4,7,6,5,8]])
    assert compare_meshes(a, MeshSnapshot(points, {'quad2': reflected}))['identical']
    incorrect = np.arange(9);incorrect[[4,6]]=incorrect[[6,4]]
    assert not compare_meshes(a, MeshSnapshot(points, {'quad2': incorrect[None,:]}))['identical']


def test_upper_region_excludes_extended_lower_cells_and_keeps_interface_nodes():
    a = tetra_pair()
    lower = np.array([[0., 0., -2e-8]])
    points = np.vstack([a.points_m, lower])
    elements = {'tet': np.vstack([a.elements['tet'], [0, 1, 2, 5]])}
    b = MeshSnapshot(points, elements)
    extended = points.copy(); extended[5, 2] = -8e-8
    c = MeshSnapshot(extended, elements)
    top_b, top_c = upper_submesh(b, z_min_m=0.), upper_submesh(c, z_min_m=0.)
    assert top_b.points_m.shape == (5, 3)
    assert compare_meshes(a, top_b)['identical']
    assert compare_meshes(top_b, top_c)['identical']
    assert not compare_meshes(b, c)['identical']


def test_region_rejects_elements_crossing_the_expected_partition_plane():
    a = tetra_pair()
    with pytest.raises(ValueError, match='cross'):
        upper_submesh(a, z_min_m=5e-9)


@pytest.mark.parametrize('kind,connectivity', [('tet', [[0, 1, 2, 8]]),
                                               ('tet', [[0, 1, 2, 2]]),
                                               ('tet', [[0., 1., 2., 3.]]),
                                               ('unknown', [[0, 1, 2, 3]])])
def test_invalid_or_unsupported_topology_fails_closed(kind, connectivity):
    a = tetra_pair()
    with pytest.raises(ValueError):
        MeshSnapshot(a.points_m, {kind: np.array(connectivity)})


def test_ambiguous_coincident_nodes_fail_closed_instead_of_merging_them():
    a = tetra_pair()
    points = a.points_m.copy(); points[4] = points[3]
    duplicate = MeshSnapshot(points, a.elements)
    with pytest.raises(ValueError, match='ambiguous'):
        compare_meshes(duplicate, duplicate)


def test_nonfinite_coordinates_or_nonpositive_tolerance_are_rejected():
    a = tetra_pair()
    points = a.points_m.copy(); points[0, 0] = np.nan
    with pytest.raises(ValueError):
        MeshSnapshot(points, a.elements)
    with pytest.raises(ValueError):
        compare_meshes(a, a, tolerance_m=0.)
