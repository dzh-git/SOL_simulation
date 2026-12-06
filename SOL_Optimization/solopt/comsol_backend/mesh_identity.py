"""Coordinate and cell-topology identity for independently numbered 3D meshes.

No COMSOL session is created here. Input arrays use metres, rows for nodes/cells,
and zero-based connectivity. Java ``getVertex()`` and ``getElem(type)`` return
columns, so transpose them explicitly when constructing a snapshot. Those Java
methods contain corner nodes only: they cannot certify quadratic geometry or
the EWFD finite-element space. ``tet2``/``tri2``/``edg2`` are helper input names
for complete quadratic node arrays in COMSOL's documented local node order;
they do not assert a particular export-file type spelling.

Local topology follows the installed COMSOL 6.4 API reference, Mesh Element
Numbering Conventions (comsol_api_mesh.49.039.html). Raw global vertex IDs,
element IDs and geometric entity IDs intentionally do not define identity.
Material/selection ownership and field order must be checked separately.
"""
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.spatial import cKDTree


_EDGES = {
    'vtx': (),
    'edg': ((0, 1),),
    'tri': ((0, 1), (0, 2), (1, 2)),
    'quad': ((0, 1), (0, 2), (1, 3), (2, 3)),
    'tet': ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)),
    'pyr': ((0, 1), (0, 2), (1, 3), (2, 3), (0, 4), (1, 4), (2, 4), (3, 4)),
    'prism': ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5),
              (0, 3), (1, 4), (2, 5)),
    'hex': ((0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7),
            (0, 4), (1, 5), (2, 6), (3, 7)),
}
_TOPOLOGY = {kind: (count, _EDGES[kind]) for kind, count in
             [('vtx', 1), ('edg', 2), ('tri', 3), ('quad', 4), ('tet', 4),
              ('pyr', 5), ('prism', 6), ('hex', 8)]}
for _kind, _corners in [('edg', 2), ('tri', 3), ('tet', 4)]:
    # Split each edge at its associated quadratic node. This preserves the
    # association, unlike merely sorting all 10 tetrahedron node numbers.
    _links = tuple(link for k, (i, j) in enumerate(_EDGES[_kind])
                   for link in ((i, _corners+k), (_corners+k, j)))
    _TOPOLOGY[_kind+'2'] = (_corners+len(_EDGES[_kind]), _links)
# COMSOL's quadratic quadrilateral interleaves its center node at local index 6.
_TOPOLOGY['quad2'] = (9, ((0,4),(4,1),(0,5),(5,2),(1,7),(7,3),(2,8),(8,3),
                           (6,4),(6,5),(6,7),(6,8)))


@dataclass(frozen=True)
class MeshSnapshot:
    """A copy of physical nodes and explicitly typed cell connectivity."""
    points_m: np.ndarray
    elements: dict

    def __post_init__(self):
        points = np.array(self.points_m, dtype=float, copy=True)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('Finite nonempty (node, 3) coordinates in metres required')
        blocks = {}
        for kind, raw in self.elements.items():
            if kind not in _TOPOLOGY:
                raise ValueError(f'Unsupported element topology {kind!r}; supply an explicit supported type')
            cells = np.asarray(raw)
            if cells.dtype.kind not in 'iu' or cells.ndim != 2 or cells.shape[1] != _TOPOLOGY[kind][0]:
                raise ValueError(f'{kind} requires an integer (element, local node) array')
            if np.any(cells < 0) or np.any(cells >= len(points)):
                raise ValueError('Connectivity contains an out-of-range zero-based node index')
            if len(cells) and np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0):
                raise ValueError('An element cannot contain repeated node indices')
            cells = np.array(cells, dtype=np.int64, copy=True)
            cells.setflags(write=False)
            blocks[kind] = cells
        if not blocks or not any(len(cells) for cells in blocks.values()):
            raise ValueError('At least one mesh element required')
        points.setflags(write=False)
        object.__setattr__(self, 'points_m', points)
        object.__setattr__(self, 'elements', MappingProxyType(blocks))


def _cell_keys(cells, kind, node_map):
    """Topology in physical-node IDs, independent of valid local numbering."""
    links = _TOPOLOGY[kind][1]
    result = Counter()
    for cell in node_map[cells]:
        vertices = tuple(sorted(map(int, cell)))
        edges = tuple(sorted(tuple(sorted((int(cell[i]), int(cell[j])))) for i, j in links))
        result[(vertices, edges)] += 1
    return result


def compare_meshes(reference, candidate, *, tolerance_m=1e-15):
    """Match nodes bijectively by absolute Euclidean distance, then cell graphs.

    Fail closed on coincident/ambiguous nodes rather than silently welding them.
    Comparison neither rescales coordinates nor fits a rigid transformation.
    The tolerance is not a rounding-bin width, so bin boundaries cannot create
    false mismatches. Cell multiplicity and type are part of the comparison.
    """
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError('Positive finite absolute tolerance in metres required')
    result = {'identical': False, 'reason': None, 'tolerance_m': float(tolerance_m),
              'reference_nodes': len(reference.points_m), 'candidate_nodes': len(candidate.points_m),
              'max_node_distance_m': None,
              'reference_elements': {k: len(v) for k, v in reference.elements.items()},
              'candidate_elements': {k: len(v) for k, v in candidate.elements.items()}}
    for snapshot in (reference, candidate):
        if cKDTree(snapshot.points_m).query_pairs(2*tolerance_m):
            raise ValueError('Coordinate mapping is ambiguous: node separation <= twice the tolerance')
    if len(reference.points_m) != len(candidate.points_m):
        result['reason'] = 'node_count'
        return result
    distance, mapping = cKDTree(reference.points_m).query(candidate.points_m)
    result['max_node_distance_m'] = float(np.max(distance))
    if np.any(distance > tolerance_m):
        result['reason'] = 'node_coordinates'
        return result
    if len(np.unique(mapping)) != len(mapping):
        raise ValueError('Coordinate mapping is ambiguous: mapping is not one-to-one')
    kinds = {k for k, v in reference.elements.items() if len(v)}
    if kinds != {k for k, v in candidate.elements.items() if len(v)}:
        result['reason'] = 'element_types'
        return result
    reference_map = np.arange(len(reference.points_m))
    for kind in sorted(kinds):
        if _cell_keys(reference.elements[kind], kind, reference_map) != _cell_keys(candidate.elements[kind], kind, mapping):
            result['reason'] = 'element_topology'
            return result
    result.update(identical=True, reason='identical')
    return result


def upper_submesh(snapshot, *, z_min_m, plane_tolerance_m=1e-15):
    """Keep cells entirely on/above a predeclared horizontal partition plane.

    Crossing cells are an error: selecting by centroid would hide changes at
    the intended frozen boundary. Interface cells/nodes are retained, and
    unused lower nodes are removed. Use the same plane in both depth models.
    """
    if not np.isfinite(z_min_m) or not np.isfinite(plane_tolerance_m) or plane_tolerance_m < 0:
        raise ValueError('Finite partition plane and nonnegative absolute plane tolerance required')
    blocks = {}
    z = snapshot.points_m[:, 2]
    for kind, cells in snapshot.elements.items():
        if not len(cells):
            continue
        cell_z = z[cells]
        below = np.min(cell_z, axis=1) < z_min_m-plane_tolerance_m
        above = np.max(cell_z, axis=1) > z_min_m+plane_tolerance_m
        if np.any(below & above):
            raise ValueError(f'{kind} cells cross the required fixed partition plane')
        kept = cells[~below]
        if len(kept):
            blocks[kind] = kept
    if not blocks:
        raise ValueError('Upper submesh has no elements')
    used = np.unique(np.concatenate([cells.ravel() for cells in blocks.values()]))
    remap = np.full(len(snapshot.points_m), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return MeshSnapshot(snapshot.points_m[used], {kind: remap[cells] for kind, cells in blocks.items()})
