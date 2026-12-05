"""COMSOL6.4 full Cartesian near-field models through mph/Java only.

2D models are strip experiments, not axisymmetric m=0 approximations.
3D models enforce square Bloch periodicity, including the PML side faces.
"""
from pathlib import Path
import json
import time
import numpy as np
from ..configuration import write_json
from ..geometry.coding import merged_rings
from .background import background_expressions, native_to_cylindrical, Z0


def start_server(cfg):
    import mph
    # Explicit client/server avoids Anaconda native-library collisions.
    options={'cores':cfg['comsol']['cores'],'version':cfg['comsol']['version']}
    memory_mode=cfg['comsol'].get('assembly_memory_mode','default')
    if memory_mode!='default':options['arguments']=['-memoptassem',memory_mode]
    server = mph.Server(**options)
    try:
        client = mph.Client(version=cfg['comsol']['version'], port=server.port)
    except Exception:
        server.stop()
        raise
    return client, server


def build_model(client, cfg, out, kind='planar', pattern=None, uniform=False):
    from jpype import JInt, JArray
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    g, p, s = (cfg[key] for key in ('geometry', 'physics', 'comsol'))
    if kind == 'planar' and s.get('strip_boundary') == 'periodic_supercell':
        kind = 'planar_periodic'
    dim = 3 if kind in ('periodic3d','extruded3d') else 2
    if kind not in ('planar', 'planar_periodic', 'periodic3d','extruded3d'):
        raise ValueError('Unknown COMSOL model kind')
    periodic_sides = kind in ('planar_periodic', 'periodic3d','extruded3d')
    pattern = pattern if pattern is not None else g['binary_pattern']
    if pattern is None or not pattern or set(pattern)-{'0', '1'}:
        raise ValueError('An explicit binary pattern is required')
    if dim==3 and s.get('reference3d_mesh')=='uniform_swept' and len(set(pattern))!=1:
        raise ValueError('uniform_swept mesh is restricted to uniform all-zero/all-one controls')
    dr, height = g['cell_width_nm']*1e-9, g['ring_height_nm']*1e-9
    width = g['period_um']*1e-6 if dim == 3 else len(pattern)*dr+2*s['guard_nm']*1e-9
    if dim == 2 and periodic_sides:
        width = max(len(pattern), s.get('supercell_cells', len(pattern)))*dr+2*s['guard_nm']*1e-9
    extrusion=None
    if kind=='extruded3d':
        if uniform:raise ValueError('Diagnostic extrusion does not support uniform override')
        from .dimensional import extrusion_plan
        extrusion=extrusion_plan(cfg,pattern)
        width=extrusion['width_m']
    bottom, top, thick = -s['substrate_depth_nm']*1e-9, height+s['air_height_nm']*1e-9, s['pml_nm']*1e-9
    if dim==3 and s.get('reference3d_excitation','scattered_legacy')=='periodic_ports':
        from .ports import periodic_port_plan
        periodic_port_plan(cfg,{'dimension':3,'width_m':width,'bottom_m':bottom,'top_m':top})
    model = client.create('SOL_'+out.name)
    j = model.java
    j.label('SOL.mph')
    j.modelPath(str(out.resolve()))
    parameters = {'lambda0': f"{p['wavelength_nm']}[nm]", 'E0': str(p['amplitude_V_per_m']),
                  'na': str(p['incident_n']), 'ng': str(complex(p['substrate_n'], -p['substrate_kappa'])).replace('j', 'i'),
                  'k0': '2*pi/lambda0', 'rr': '(na-ng)/(na+ng)', 'tt': '2*na/(na+ng)'}
    for key, value in parameters.items():
        j.param().set(key, value)
    j.component().create('comp1', True)
    c = j.component('comp1')
    c.geom().create('geom1', dim)
    geom = c.geom('geom1')
    geom.lengthUnit('m')

    def box(tag, pos, sizes):
        geom.create(tag, 'Block' if dim == 3 else 'Rectangle')
        node = geom.feature(tag)
        node.set('pos', list(map(float, pos)))
        node.set('size', list(map(float, sizes)))
        node.set('selresult', 'on')
        node.set('selresultshow', 'all')

    if dim == 2:
        box('core', [-width/2, bottom], [width, top-bottom])
        side = 0. if periodic_sides else thick
        box('pmltop', [-width/2-side, top], [width+2*side, thick])
        box('pmlbottom', [-width/2-side, bottom-thick], [width+2*side, thick])
        if not periodic_sides:
            box('pmlleft', [-width/2-thick, bottom], [thick, top-bottom])
            box('pmlright', [width/2, bottom], [thick, top-bottom])
        box('substrate', [-width/2-side, bottom-thick], [width+2*side, -bottom+thick])
        segments = [(0., len(pattern)*dr)] if uniform and '1' in pattern else merged_rings(pattern, dr)
        for i, (a, b) in enumerate(segments):
            a, b = (0., width+2*side) if uniform else (a, b)
            origin = -width/2-side if uniform else -len(pattern)*dr/2
            box(f'ring{i}', [origin+a, 0.], [b-a, height])
        ring_selections = [f'geom1_ring{i}_dom' for i in range(len(segments))]
        pml_tags = ('pmltop', 'pmlbottom') if periodic_sides else ('pmltop', 'pmlbottom', 'pmlleft', 'pmlright')
        pml_selections = [f'geom1_{t}_dom' for t in pml_tags]
    else:
        box('core', [-width/2, -width/2, bottom], [width, width, top-bottom])
        box('pmltop', [-width/2, -width/2, top], [width, width, thick])
        box('pmlbottom', [-width/2, -width/2, bottom-thick], [width, width, thick])
        box('substrate', [-width/2, -width/2, bottom-thick], [width, width, -bottom+thick])
        segments = [] if extrusion else merged_rings(pattern, dr, width)
        if extrusion:
            for i,(a,b) in enumerate(extrusion['segments_m']):
                box(f'strip{i}',[a,-width/2,0.],[b-a,width,height])
        features = []
        for i, (a, b) in enumerate(segments):
            outer = f'outer{i}'
            geom.create(outer, 'Cylinder')
            geom.feature(outer).set('r', float(b))
            geom.feature(outer).set('h', float(height))
            geom.feature(outer).set('pos', [0., 0., 0.])
            if a > 0:
                inner, tag = f'inner{i}', f'annulus{i}'
                geom.create(inner, 'Cylinder')
                geom.feature(inner).set('r', float(a))
                geom.feature(inner).set('h', float(height))
                geom.create(tag, 'Difference')
                geom.feature(tag).selection('input').set([outer])
                geom.feature(tag).selection('input2').set([inner])
                features.append(tag)
            else:
                features.append(outer)
        if features:
            geom.create('rings_union', 'Union')
            geom.feature('rings_union').selection('input').set(features)
            box('clip', [-width/2, -width/2, 0.], [width, width, height])
            geom.create('relief', 'Intersection')
            geom.feature('relief').selection('input').set(['rings_union', 'clip'])
            geom.feature('relief').set('selresult', 'on')
            ring_selections = ['geom1_relief_dom']
        else:
            ring_selections = []
        if extrusion:
            ring_selections=[f'geom1_strip{i}_dom' for i in range(len(extrusion['segments_m']))]
        pml_selections = ['geom1_pmltop_dom', 'geom1_pmlbottom_dom']
    geom.run()

    def union(tag, inputs, entity_dimension=dim):
        if inputs:
            c.selection().create(tag, 'Union')
            c.selection(tag).set('entitydim', JInt(entity_dimension))
            c.selection(tag).set('input', inputs)
        else:
            c.selection().create(tag, 'Explicit')
            c.selection(tag).geom('geom1', entity_dimension)
            c.selection(tag).set(JArray(JInt)([]))

    union('pml_domains', pml_selections)
    union('physical_domains', ['geom1_core_dom'])
    union('ring_domains', ring_selections)
    c.coordSystem().create('pml1', 'geom1', 'PML')
    pml = c.coordSystem('pml1')
    pml.selection().named('pml_domains')
    pml.set('ScalingType', 'Cartesian')
    pml.set('stretchingType', 'polynomial')
    pml.set('wavelengthSourceType', 'userDefined')
    pml.set('typicalWavelength', 'lambda0/na')

    def material(tag, n, kappa, selection=None):
        c.material().create(tag, 'Common')
        mat = c.material(tag)
        if selection:
            mat.selection().named(selection)
        else:
            mat.selection().all()
        mat.propertyGroup('def').set('relpermittivity', str(complex(n, -kappa)**2).replace('j', 'i'))
        mat.propertyGroup('def').set('relpermeability', '1')
        mat.propertyGroup('def').set('electricconductivity', '0[S/m]')

    material('air', p['incident_n'], 0.)
    material('gan', p['substrate_n'], p['substrate_kappa'], 'geom1_substrate_dom')
    if ring_selections:
        material('relief_material', p['ring_n'], p['ring_kappa'], 'ring_domains')
    c.physics().create('ewfd', 'ElectromagneticWavesFrequencyDomain', 'geom1')
    ewfd = c.physics('ewfd')
    if dim == 2:
        ewfd.prop('components').set('components', 'threecomponent')
    order = s['reference3d_order'] if dim == 3 else s['field_order']
    ewfd.prop('ShapeProperty').set('order_electricfield', str(order))
    ewfd.prop('BackgroundField').set('SolveFor', 'scatteredField')
    ewfd.prop('BackgroundField').set('WaveType', 'userdef')
    ewfd.prop('BackgroundField').set('Eb', background_expressions(dim))
    ewfd.feature('wee1').set('DisplacementFieldModel', 'RelativePermittivity')

    if periodic_sides:
        tol = width*1e-7
        for axis in (('x', 'y') if dim == 3 else ('x',)):
            pair = []
            for sign, side in [(-1, 'low'), (1, 'high')]:
                tag = axis+'_'+side
                c.selection().create(tag, 'Box')
                sel = c.selection(tag)
                sel.set('entitydim', JInt(dim-1))
                sel.set('condition', 'inside')
                for key in (('x', 'y') if dim == 3 else ('x',)):
                    sel.set(key+'min', -width/2-tol)
                    sel.set(key+'max', width/2+tol)
                vertical = 'z' if dim == 3 else 'y'
                sel.set(vertical+'min', bottom-thick-tol)
                sel.set(vertical+'max', top+thick+tol)
                sel.set(axis+'min', sign*width/2-tol)
                sel.set(axis+'max', sign*width/2+tol)
                if not len(sel.entities()):
                    raise ValueError(f'Empty periodic side selection {tag}')
                pair.append(tag)
            union('periodic_'+axis, pair, dim-1)
            ewfd.create('pc'+axis, 'PeriodicCondition', dim-1)
            pc = ewfd.feature('pc'+axis)
            pc.selection().named('periodic_'+axis)
            pc.set('PeriodicType', 'Floquet')
            pc.set('Floquet_source', 'UserDefined')
            pc.set('kFloquet', ['0', '0', '0'])

    excitation=s.get('reference3d_excitation','scattered_legacy')
    port_settings=None
    if dim==3 and excitation=='periodic_ports':
        from .ports import install_periodic_ports
        try:
            port_settings=install_periodic_ports(model,cfg,{'dimension':dim,'width_m':width,'bottom_m':bottom,'top_m':top},pattern)
        except Exception:
            model.save(out/'model_failed_port_setup.mph')
            raise
    c.mesh().create('mesh1')
    mesh = c.mesh('mesh1')
    lam = p['wavelength_nm']*1e-9
    scale = s['mesh_scale']*s['mesh_order_factor']
    h_air = lam/p['incident_n']/s['wavelength_elements']*scale
    h_sub = lam/p['substrate_n']/s['wavelength_elements']*scale
    h_ring = min(lam/p['ring_n']/s['wavelength_elements']*scale,
                 min(dr, height)/s['feature_elements']*s['mesh_scale'])
    mesh.feature('size').set('custom', 'on')
    mesh.feature('size').set('hmax', h_air)
    mesh.feature('size').set('hmin', min(h_sub, h_ring)/5)
    mesh.feature('size').set('hgrad', 1.3)
    if extrusion:
        # Exact y invariance permits a thin swept discretization. This is a
        # diagnostic strip mesh, NOT the uniform-only radial stack shortcut.
        mesh.create('strip_cross_section','FreeTri')
        mesh.feature('strip_cross_section').selection().named('y_low')
        mesh.feature('strip_cross_section').create('cross_size','Size')
        cross_size=mesh.feature('strip_cross_section').feature('cross_size')
        cross_size.set('custom','on');cross_size.set('hmax',min(h_sub,h_ring))
        cross_size.set('hmaxactive',True)
        mesh.create('strip_sweep','Sweep')
        mesh.feature('strip_sweep').selection().named('physical_domains')
        mesh.feature('strip_sweep').create('invariant_layers','Distribution')
        mesh.feature('strip_sweep').feature('invariant_layers').set('numelem',JInt(2))
        extrusion['mesh']='FreeTri xz cross-section; two layers swept along invariant y'
        extrusion['cross_section_hmax_m']=min(h_sub,h_ring)
    elif periodic_sides:
        # Matching boundary meshes are required by the actual Floquet mapping.
        # Global attributes constrain FreeTet surfaces; the identical swept
        # PML distributions inherit the matched physical-interface mesh.
        for axis in (('x', 'y') if dim == 3 else ('x',)):
            tag = 'identical_'+axis
            mesh.create(tag, 'IdenticalMesh')
            if dim == 3:
                mesh.feature(tag).set('dimension', JInt(2))
            mesh.feature(tag).selection('group1').named(axis+'_low')
            mesh.feature(tag).selection('group2').named(axis+'_high')
    if dim == 2:
        mesh.create('mapped_pml', 'Map')
        mesh.feature('mapped_pml').selection().named('pml_domains')
        mesh.feature('mapped_pml').create('size1', 'Size')
        ps = mesh.feature('mapped_pml').feature('size1')
        ps.set('custom', 'on')
        ps.set('hmax', min(thick/s['pml_layers'], h_sub))
        ps.set('hmaxactive', True)
    if not extrusion:
        mesh.create('physical_mesh', 'FreeTet' if dim == 3 else 'FreeTri')
        mesh.feature('physical_mesh').selection().named('physical_domains')
    for tag, selection, value in ([] if extrusion else [('sub_size', 'geom1_substrate_dom', h_sub),
                                   ('ring_size', 'ring_domains', h_ring)]):
        if tag == 'ring_size' and not ring_selections:
            continue
        mesh.feature('physical_mesh').create(tag, 'Size')
        size = mesh.feature('physical_mesh').feature(tag)
        size.selection().named(selection)
        size.set('custom', 'on')
        size.set('hmax', value)
        size.set('hmaxactive', True)
        size.set('hmin', value/5)
        size.set('hminactive', True)
    if dim == 3 and not extrusion:
        mesh.create('swept_pml', 'Sweep')
        mesh.feature('swept_pml').selection().named('pml_domains')
        mesh.feature('swept_pml').create('distribution', 'Distribution')
        mesh.feature('swept_pml').feature('distribution').set('numelem', JInt(s['pml_layers']))
    j.study().create('std1')
    j.study('std1').create('freq', 'Frequency')
    j.study('std1').feature('freq').set('plist', 'c_const/lambda0')
    model.save(out/'model_built.mph')
    mesh.run()
    structured_plan=None
    if dim==3 and s.get('reference3d_mesh')=='uniform_swept':
        from .structured_control import install_uniform_stack
        structured_plan=install_uniform_stack(model,cfg,pattern,transverse_elements=2,layers_per_domain=80)
        write_json(out/'structured_mesh_plan.json',structured_plan)
        model.save(out/'before_structured_mesh.mph');mesh.run()
    stats = {'dimension': dim, 'kind': kind, 'domains': int(geom.getNDomains()),
             'field_order': order,
             'elements': int(mesh.getNumElem()), 'h_air_m': h_air, 'h_substrate_m': h_sub,
             'h_relief_m': h_ring, 'periodic_boundaries': periodic_sides,
             'physical_domains': list(map(int, c.selection('physical_domains').entities())),
             'pml_domains': list(map(int, c.selection('pml_domains').entities())),
             'substrate_model': 'homogeneous halfspace truncated by periodic outgoing ports' if port_settings else 'halfspace truncated by matched layer',
             'width_m': width, 'bottom_m': bottom, 'top_m': top}
    stats['excitation']='periodic_ports' if port_settings else 'scattered_legacy'
    if extrusion:stats['diagnostic_extrusion']=extrusion
    if structured_plan:stats['structured_mesh']=structured_plan
    if port_settings:stats['port_settings']=port_settings
    write_json(out/'mesh_info.json', stats)
    model.save(out/'model_pre_solve.mph')
    return model, stats


def interpolate(model, coords):
    """Return finite complex total Cartesian E/H; options precede selection."""
    import jpype
    j = model.java
    tag = 'python_interp'
    if tag in list(j.result().numerical().tags()):
        j.result().numerical().remove(tag)
    j.result().numerical().create(tag, 'Interp')
    node = j.result().numerical(tag)
    coords = np.asarray(coords, float)
    try:
        node.set('expr', ['ewfd.Ex', 'ewfd.Ey', 'ewfd.Ez', 'ewfd.Hx', 'ewfd.Hy', 'ewfd.Hz'])
        node.set('data', 'dset1')
        node.set('edim', str(coords.shape[0]))
        node.set('ext', 0.)
        node.set('matherr', 'on')
        node.selection().all()
        node.setInterpolationCoordinates(jpype.JArray(jpype.JDouble, 2)(coords.tolist()))
        re = np.asarray(node.getData(), float)
        im = np.asarray(node.getImagData(), float) if node.isComplex() else np.zeros_like(re)
        fields = (re+1j*im).reshape(6, -1)
        if fields.shape[-1] != coords.shape[1] or not np.all(np.isfinite(fields)):
            raise ValueError('Invalid complex COMSOL interpolation export')
        return fields
    finally:
        j.result().numerical().remove(tag)


def solve(model, cfg, out, polarization='TM', dim=2):
    out = Path(out)
    j = model.java
    background=j.component('comp1').physics('ewfd').prop('BackgroundField')
    if str(background.getString('SolveFor'))=='scatteredField':
        background.set('Eb', background_expressions(dim, polarization))
    model.save(out/f'pre_{polarization}.mph')
    j.study('std1').createAutoSequences('all')
    for tag in j.sol().tags():
        for station_tag in j.sol(tag).feature().tags():
            station = j.sol(tag).feature(station_tag)
            if str(station.getType()) == 'Stationary':
                if cfg['comsol'].get('constraint_elimination') == 'sparse':
                    advanced = [str(name) for name in station.feature().tags()
                                if str(station.feature(name).getType()) == 'Advanced']
                    if not advanced:
                        station.create('advanced_sparse', 'Advanced')
                        advanced = ['advanced_sparse']
                    for name in advanced:
                        station.feature(name).set('nullfun', 'flspnull')
                for direct_tag in station.feature().tags():
                    direct = station.feature(direct_tag)
                    if str(direct.getType()) == 'Direct':
                        direct.set('linsolver', cfg['comsol']['solver'].lower())
                        # Actual6.4 PARDISO reports auto/on/off (not automatic).
                        direct.set('ooc', cfg['comsol'].get('out_of_core','auto'))
                        memory=cfg['comsol'].get('solver_memory_mb',0.)
                        if memory>0:
                            direct.set('incore','manual');direct.set('oocmemory',float(memory))
    started = time.perf_counter()
    j.study('std1').run()
    elapsed = time.perf_counter()-started
    model.save(out/f'solved_{polarization}.mph')
    record = {'polarization': polarization, 'seconds': elapsed,
              'degrees_of_freedom': int(j.sol('sol1').getSize()[0]), 'status': 'solved',
              'constraint_elimination': cfg['comsol'].get('constraint_elimination', 'auto')}
    record.update(out_of_core=cfg['comsol'].get('out_of_core','auto'),solver_memory_mb=cfg['comsol'].get('solver_memory_mb',0.))
    write_json(out/f'solver_{polarization}.json', record)
    return record


def _poynting(fields):
    return .5*np.real(np.cross(fields[:3].T, fields[3:].conj().T)).T


def power_audit(model, cfg, stats, dim):
    """Physical closed rectangle/prism, away from the PML interface."""
    width = stats['width_m']
    step = min(cfg['geometry']['cell_width_nm']*1e-9/4, 20e-9)
    ztop, zbottom = (cfg['geometry']['ring_height_nm']*1e-9+stats['top_m'])/2, stats['bottom_m']/2
    if dim == 2:
        a = width/2 if stats['periodic_boundaries'] else width/2-cfg['comsol']['guard_nm']*.5e-9
        x = np.linspace(-a, a, max(20, int(2*a/step))+1)
        z = np.linspace(zbottom, ztop, max(20, int((ztop-zbottom)/step))+1)
        top = _poynting(interpolate(model, np.array([x, np.full_like(x, ztop)])))
        count=max(12,int(np.ceil(width/step)))
        air_x=(np.arange(count)+.5)*width/count-width/2
        air=interpolate(model,np.array([air_x,np.full(count,ztop)]))
        air_e,air_h=native_to_cylindrical(air[:3]),native_to_cylindrical(air[3:])
        bottom = _poynting(interpolate(model, np.array([x, np.full_like(x, zbottom)])))
        left = _poynting(interpolate(model, np.array([np.full_like(z, -a), z])))
        right = _poynting(interpolate(model, np.array([np.full_like(z, a), z])))
        trap = getattr(np, 'trapezoid', np.trapz)
        ptop, pbottom = float(trap(top[1], x)), float(-trap(bottom[1], x))
        sides = [float(-trap(left[0], z)), float(trap(right[0], z))]
        pin = cfg['physics']['amplitude_V_per_m']**2*cfg['physics']['incident_n']/(2*Z0)*2*a
        unit, area = 'W/m', 2*a
    else:
        n = max(12, int(np.ceil(width/step)))
        axis = (np.arange(n)+.5)*width/n-width/2
        xx, yy = np.meshgrid(axis, axis, indexing='xy')
        coords = np.array([xx.ravel(), yy.ravel(), np.full(xx.size, ztop)])
        air=interpolate(model, coords)
        air_e,air_h=air[:3].reshape(3,n,n),air[3:].reshape(3,n,n)
        top = _poynting(air)[2]
        coords[2] = zbottom
        bottom = _poynting(interpolate(model, coords))[2]
        ptop, pbottom = float(top.mean()*width**2), float(-bottom.mean()*width**2)
        nz = max(20, int(np.ceil((ztop-zbottom)/step)))
        z = zbottom+(np.arange(nz)+.5)*(ztop-zbottom)/nz
        aa, zz = np.meshgrid(axis, z, indexing='xy')
        sides = []
        for comp in (0, 1):
            for sign in (-1, 1):
                coordinates = [aa.ravel(), aa.ravel(), zz.ravel()]
                coordinates[comp] = np.full(aa.size, sign*width/2)
                values = _poynting(interpolate(model, np.array(coordinates)))[comp]
                sides.append(float(sign*values.mean()*width*(ztop-zbottom)))
        pin = cfg['physics']['amplitude_V_per_m']**2*cfg['physics']['incident_n']/(2*Z0)*width**2
        unit, area = 'W', width**2
    absorption = 0.
    absorption_source = 'exact analytic zero for configured lossless materials'
    if cfg['physics']['ring_kappa'] or cfg['physics']['substrate_kappa']:
        tag = 'absorption_integral'
        node = model.java.result().numerical()
        node.create(tag, 'IntVolume' if dim == 3 else 'IntSurface')
        integral = model.java.result().numerical(tag)
        integral.set('data', 'dset1')
        vertical = 'z' if dim == 3 else 'y'
        condition = f'({vertical}>={zbottom:.17g})&&({vertical}<={ztop:.17g})'
        if dim == 2:
            condition += f'&&(x>={-a:.17g})&&(x<={a:.17g})'
        integral.set('expr', f'if({condition},ewfd.Qh,0)')
        integral.selection().named('physical_domains')
        absorption = float(np.asarray(integral.getReal()).sum())
        node.remove(tag)
        absorption_source = 'COMSOL volume integral restricted to the recorded physical audit box'
    residual = ptop+pbottom+sum(sides)+absorption
    from .incident import incident_audit
    incoming=incident_audit(air_e,air_h,width,cfg['si']['wavelength_m'],cfg['physics']['incident_n'],ztop,
        cfg['physics']['amplitude_V_per_m'],polarization='TE' if dim==2 and np.linalg.norm(air_e[1])>np.linalg.norm(air_e[0]) else 'TM',
        tolerance=cfg['locality']['numerical_tolerance'])
    return {'status': 'measured', 'unit': unit, 'incident_power': pin,
            'top_net_outward': ptop, 'bottom_net_outward': pbottom,
            'transmission': pbottom/pin, 'reflection': incoming['reflection_prescribed_incident_power'],
            'reflection_from_assumed_incident_and_top_net':(ptop+pin)/pin,
            'incident_source_check':incoming,
            'side_outward': sides, 'side_net': sum(sides), 'absorption': absorption,
            'absorption_source': absorption_source, 'closed_box_residual': residual,
            'balance_relative': abs(residual)/pin, 'width_m': width,
            'top_z_m': ztop, 'bottom_z_m': zbottom, 'control_area_or_length': area,
            'limitation': None if not absorption else 'indicator-restricted volume quadrature requires separate loss/mesh convergence'}


def export_solution(model, cfg, out, stats, polarization='TM'):
    out = Path(out)
    dim = stats['dimension']
    depth = cfg['comsol']['extraction_depth_nm']*1e-9
    if dim == 2:
        dr = cfg['geometry']['cell_width_nm']*1e-9
        n = cfg['comsol']['samples_per_cell']
        offset = (np.arange(n)+.5)*dr/n-dr/2
        values = interpolate(model, np.array([offset, np.full(n, -depth)]))
        e, h = native_to_cylindrical(values[:3]), native_to_cylindrical(values[3:])
        scan_x = np.linspace(-stats['width_m']/2+1e-12, stats['width_m']/2-1e-12,
                             max(100, int(stats['width_m']/10e-9))+1)
        scan = interpolate(model, np.array([scan_x, np.full_like(scan_x, -depth)]))
        data = {'offset_m': offset, 'E': e, 'H': h, 'scan_x_m': scan_x,
                'scan_E': native_to_cylindrical(scan[:3]), 'scan_H': native_to_cylindrical(scan[3:])}
        upper_z = (cfg['geometry']['ring_height_nm']+cfg['comsol']['air_height_nm']/2)*1e-9
        upper = interpolate(model, np.array([offset, np.full(n, upper_z)]))
        data.update(upper_E=native_to_cylindrical(upper[:3]),
                    upper_H=native_to_cylindrical(upper[3:]), upper_z_m=upper_z)
    else:
        width = stats['width_m']
        n = int(np.ceil(width/(cfg['propagation']['source_step_nm']*1e-9)))
        axis = (np.arange(n)+.5)*width/n-width/2
        xx, yy = np.meshgrid(axis, axis, indexing='xy')
        values = interpolate(model, np.array([xx.ravel(), yy.ravel(), np.full(xx.size, -depth)]))
        data = {'x_m': axis, 'y_m': axis, 'E': values[:3].reshape(3, n, n),
                'H': values[3:].reshape(3, n, n)}
        fine_axis = (np.arange(2*n)+.5)*width/(2*n)-width/2
        fx, fy = np.meshgrid(fine_axis, fine_axis, indexing='xy')
        fine = interpolate(model, np.array([fx.ravel(), fy.ravel(), np.full(fx.size, -depth)]))
        data.update(x_fine_m=fine_axis, y_fine_m=fine_axis,
                    E_fine=fine[:3].reshape(3, 2*n, 2*n),
                    H_fine=fine[3:].reshape(3, 2*n, 2*n))
        check_depth = (depth+cfg['comsol']['substrate_depth_nm']*1e-9)/2
        check = interpolate(model, np.array([fx.ravel(), fy.ravel(), np.full(fx.size, -check_depth)]))
        data.update(check_depth_m=check_depth, check_distance_m=check_depth-depth,
                    check_E=check[:3].reshape(3, 2*n, 2*n),
                    check_H=check[3:].reshape(3, 2*n, 2*n))
    # Preserve the complete air plane used for independent incoming/reflected
    # modal audits. A central strip sample cannot certify global illumination.
    incident_z=(cfg['si']['height_m']+stats['top_m'])/2
    audit_step=min(cfg['si']['cell_width_m']/4,20e-9)
    nair=max(12,int(np.ceil(stats['width_m']/audit_step)))
    air_axis=(np.arange(nair)+.5)*stats['width_m']/nair-stats['width_m']/2
    if dim==2:
        air=interpolate(model,np.array([air_axis,np.full(nair,incident_z)]))
        data.update(incident_x_m=air_axis,incident_z_m=incident_z,
                    incident_E=native_to_cylindrical(air[:3]),incident_H=native_to_cylindrical(air[3:]))
    else:
        ax,ay=np.meshgrid(air_axis,air_axis,indexing='xy')
        air=interpolate(model,np.array([ax.ravel(),ay.ravel(),np.full(ax.size,incident_z)]))
        data.update(incident_x_m=air_axis,incident_y_m=air_axis,incident_z_m=incident_z,
                    incident_E=air[:3].reshape(3,nair,nair),incident_H=air[3:].reshape(3,nair,nair))
    metadata = {'source': 'COMSOL', 'source_model': str((out/f'solved_{polarization}.mph').resolve()),
                'component_basis': 'r,phi,z' if dim == 2 else 'x,y,z',
                'time_factor': 'exp(+i omega t)', 'propagation': 'downward exp(-i beta depth)',
                'extraction_depth_m': depth, 'dimension': dim,
                'field_type': 'complex total E/H, background included exactly once'}
    metadata['formulation']=stats.get('excitation','scattered_legacy')
    from ..response_database.store import file_hash
    metadata['source_model_sha256'] = file_hash(out/f'solved_{polarization}.mph')
    from ..configuration import signature
    metadata['source_configuration_signature'] = signature(cfg)
    if (out/'task.json').is_file():
        metadata['source_task_signature'] = signature(json.loads((out/'task.json').read_text(encoding='utf8')))
    data['metadata_json'] = json.dumps(metadata)
    np.savez_compressed(out/f'fields_{polarization}.npz', **data)
    audit = power_audit(model, cfg, stats, dim)
    write_json(out/f'power_{polarization}.json', audit)
    return data, audit
