"""Uniform-only, low-DOF mapped/swept 3D mesh control using documented6.4 API.

No client/server is started and no study is run here. The caller must load a copy
of a preserved model and save the variant to a fresh directory. This helper
changes mesh1 and adds geometric selections only; x/y Floquet physics remains.

Official6.4 reference and installed matching HTML basenames:
  Map:          comsol_api_mesh.49.091.html
  Sweep:        comsol_api_mesh.49.102.html
  Distribution: comsol_api_mesh.49.074.html
  Selections:   comsol_api_mesh.49.016.html
  Box:          comsol_api_general.47.56.html
  Clear mesh:   comsol_api_mesh.49.013.html
All are under https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/ .
"""
from math import isfinite
import numpy as np
from ..configuration import normalized
from ..geometry.coding import cell_count

DOC_ROOT = 'https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/'
API_SOURCES = {name: DOC_ROOT + filename for name, filename in {
    'Map': 'comsol_api_mesh.49.091.html', 'Sweep': 'comsol_api_mesh.49.102.html',
    'Distribution': 'comsol_api_mesh.49.074.html', 'mesh selections': 'comsol_api_mesh.49.016.html',
    'Box selection': 'comsol_api_general.47.56.html', 'clear mesh': 'comsol_api_mesh.49.013.html',
}.items()}


def stack_plan(cfg, pattern, transverse_elements=2, layers_per_domain=40):
    """Describe a simple uniform square stack, rejecting patterned structures."""
    cfg = normalized(cfg)
    if not pattern or set(pattern) - {'0', '1'} or len(set(pattern)) != 1:
        raise ValueError('Structured control is restricted to uniform all-zero/all-one patterns')
    width = cfg['si']['period_m']
    if len(pattern) != cell_count(width, cfg['si']['cell_width_m']):
        raise ValueError('Uniform pattern must cover the full square through its corners')
    if type(transverse_elements) is not int or transverse_elements not in (1, 2):
        raise ValueError('Bounded uniform control requires one or two transverse elements per axis')
    if type(layers_per_domain) is not int or not 1 <= layers_per_domain <= 200:
        raise ValueError('layers_per_domain must be an integer in1..200')
    if cfg['geometry']['period_um'] > cfg['locality']['validation_period_um']:
        raise ValueError('Structured control is restricted to the small validation domain')
    s = cfg['comsol']
    bottom = -s['substrate_depth_nm']*1e-9
    height = cfg['si']['height_m']
    top = height+s['air_height_nm']*1e-9
    pml = s['pml_nm']*1e-9
    levels = [bottom-pml, bottom, 0.]
    if pattern[0] == '1':
        levels.append(height)
    levels += [top, top+pml]
    if not all(isfinite(v) for v in levels) or np.any(np.diff(levels) <= 0):
        raise ValueError('Expected a strictly increasing stacked geometry')
    tol = max(width, top-bottom+2*pml)*1e-7

    def bounds(lo, hi):
        return {'xmin': -width/2-tol, 'xmax': width/2+tol,
                'ymin': -width/2-tol, 'ymax': width/2+tol,
                'zmin': lo-tol, 'zmax': hi+tol}

    return {'control': 'uniform_only_mapped_bottom_then_explicit_stacked_sweeps',
            'pattern': pattern, 'period_m': width, 'z_interfaces_m': levels,
            'expected_stack_domains': len(levels)-1,
            'transverse_elements_per_axis': transverse_elements,
            'layers_per_domain': layers_per_domain,
            'expected_hex_elements': transverse_elements**2*layers_per_domain*(len(levels)-1),
            'source_face': {'entity_dimension': 2, 'bounds_m': bounds(levels[0], levels[0])},
            'source_edges': {'entity_dimension': 1, 'bounds_m': bounds(levels[0], levels[0])},
            'interfaces': [{'entity_dimension': 2, 'bounds_m': bounds(z, z)} for z in levels],
            'domains': [{'entity_dimension': 3, 'bounds_m': bounds(lo, hi)}
                        for lo, hi in zip(levels[:-1], levels[1:])],
            'expected_geometry_bounds_m': [-width/2, width/2, -width/2, width/2, levels[0], levels[-1]],
            'preserve_physics': ['pcx', 'pcy'], 'run_solver': False, 'api_sources': API_SOURCES,
            'scope': 'Diagnostic mesh change only; no numerical accuracy or production authorization'}


def install_uniform_stack(model, cfg, pattern, transverse_elements=2, layers_per_domain=40):
    """Install, but do not build/solve, mesh1 in an already loaded model copy.

    Returns the exact discovered entity IDs and element-count plan. The caller
    should save a pre-mesh variant, run mesh1, record getNumElem(), then use the
    ordinary guarded solve/export path. Every stack domain gets its own explicit
    source and destination face, so no inferred multi-domain sweep direction is
    needed. Existing mesh features are cleared only after topology checks pass.
    """
    from jpype import JInt, JArray
    plan = stack_plan(cfg, pattern, transverse_elements, layers_per_domain)
    c = model.java.component('comp1')
    geom = c.geom('geom1')
    if int(geom.getSDim()) != 3 or int(geom.getNDomains()) != plan['expected_stack_domains']:
        raise ValueError('Model is not the expected simple3D uniform stack')
    if not np.allclose(np.asarray(geom.getBoundingBox(), float), plan['expected_geometry_bounds_m'],
                       rtol=1e-10, atol=1e-15):
        raise ValueError('Model geometric extent differs from uniform-stack configuration')
    physics_tags = set(map(str, c.physics('ewfd').feature().tags()))
    if not set(plan['preserve_physics']).issubset(physics_tags):
        raise ValueError('Original x/y Floquet periodic conditions pcx/pcy must remain present')
    for tag in plan['preserve_physics']:
        if str(c.physics('ewfd').feature(tag).getType()) != 'PeriodicCondition':
            raise ValueError('Original x/y periodic-condition feature types must remain intact')

    def box_selection(tag, specification, expected_count):
        if tag in list(map(str, c.selection().tags())):
            raise ValueError('Uniform control selections already exist; use a fresh loaded copy')
        c.selection().create(tag, 'Box')
        selection = c.selection(tag)
        selection.set('entitydim', JInt(specification['entity_dimension']))
        selection.set('condition', 'inside')
        for key, value in specification['bounds_m'].items():
            selection.set(key, float(value))
        ids = list(map(int, selection.entities()))
        if len(ids) != expected_count:
            raise ValueError(f'{tag}: expected{expected_count} geometric entities, found{ids}; mesh unchanged')
        return ids

    faces = [box_selection('sc_face_'+str(i), spec, 1)[0]
             for i, spec in enumerate(plan['interfaces'])]
    domains = [box_selection('sc_domain_'+str(i), spec, 1)[0]
               for i, spec in enumerate(plan['domains'])]
    edges = box_selection('sc_bottom_edges', plan['source_edges'], 4)
    if len(set(faces)) != len(faces) or len(set(domains)) != len(domains):
        raise ValueError('Stack face/domain selections overlap unexpectedly; mesh unchanged')
    plan['resolved_face_ids_bottom_to_top'] = faces
    plan['resolved_domain_ids_bottom_to_top'] = domains
    plan['resolved_bottom_edge_ids'] = edges
    mesh = c.mesh('mesh1')
    plan['replaced_mesh_feature_tags'] = list(map(str, mesh.feature().tags()))
    mesh.feature().clear()
    mesh.create('sc_bottom_map', 'Map')
    mapped = mesh.feature('sc_bottom_map')
    mapped.selection().geom(JInt(2)).set(JArray(JInt)([faces[0]]))
    mapped.create('sc_transverse', 'Distribution')
    distribution = mapped.feature('sc_transverse')
    distribution.selection().geom(JInt(1)).set(JArray(JInt)(edges))
    distribution.set('type', 'number')
    distribution.set('numelem', JInt(transverse_elements))
    distribution.set('equidistant', 'on')
    for index, domain in enumerate(domains):
        tag = 'sc_sweep_'+str(index)
        mesh.create(tag, 'Sweep')
        sweep = mesh.feature(tag)
        sweep.selection().geom(JInt(3)).set(JArray(JInt)([domain]))
        sweep.selection('sourceface').geom(JInt(2)).set(JArray(JInt)([faces[index]]))
        sweep.selection('targetface').geom(JInt(2)).set(JArray(JInt)([faces[index+1]]))
        sweep.set('sweeppath', 'straight')
        sweep.create('sc_axial', 'Distribution')
        axial = sweep.feature('sc_axial')
        axial.selection().geom(JInt(3)).set(JArray(JInt)([domain]))
        axial.set('type', 'predefined')
        axial.set('elemcount', JInt(layers_per_domain))
        axial.set('elemratio', 1.)
        axial.set('method', 'arithmetic')
    plan['installed_mesh_feature_tags'] = list(map(str, mesh.feature().tags()))
    return plan
