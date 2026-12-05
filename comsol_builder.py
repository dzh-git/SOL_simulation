"""COMSOL 6.4 axisymmetric EWFD builder; named selections survive pattern edits."""
from pathlib import Path
import numpy as np
from geometry import parse_pattern, export_geometry
from illumination import comsol_background_expressions
from configuration import write_json


def dimensions(cfg):
    g,s=cfg['geometry'],cfg['simulation']
    return dict(R=(g['substrate_radius_nm']+s['radial_air_extension_nm'])*1e-9,
                bottom=-(g['substrate_thickness_nm']+s['input_air_nm'])*1e-9,
                top=s['output_air_nm']*1e-9,pml=s['pml_thickness_nm']*1e-9)


def flux_surfaces(cfg):
    """A fixed closed cylinder halfway through each homogeneous air band.

    This rule depends only on geometry, never on the measured energy residual.
    It avoids evaluating curl-derived H directly on a PML interface.
    """
    g,s=cfg['geometry'],cfg['simulation']
    return dict(R=(g['substrate_radius_nm']+s['radial_air_extension_nm']/2)*1e-9,
                bottom=-(g['substrate_thickness_nm']+s['input_air_nm']/2)*1e-9,
                top=(g['ring_height_nm']+s['output_air_nm'])/2*1e-9)


def material_mesh_size(wavelength,n,k,elements_per_wavelength,decay_elements,scale):
    h=wavelength/n/elements_per_wavelength
    if k>0:
        h=min(h,wavelength/(2*np.pi*k)/decay_elements)
    return h*scale


def build_model(client,cfg,out):
    from jpype import JInt, JArray
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    export_geometry(cfg,out)
    model=client.create('SOL_'+out.name)
    j=model.java
    j.label('SOL.mph'); j.modelPath(str(out.resolve()))
    j.param().set('mode_m','1','Azimuthal exp(-i*m*phi); each half-amplitude mode solved separately')
    j.param().set('lambda0',f"{cfg['illumination']['wavelength_nm']}[nm]")
    j.component().create('comp1',True)
    c=j.component('comp1'); c.geom().create('geom1',2)
    geom=c.geom('geom1'); geom.axisymmetric(True); geom.lengthUnit('m')
    d=dimensions(cfg); R,bottom,top,pml=(d[k] for k in ('R','bottom','top','pml'))
    def rect(tag,r0,z0,width,height):
        geom.create(tag,'Rectangle'); f=geom.feature(tag)
        f.set('pos',[float(r0),float(z0)]); f.set('size',[float(width),float(height)])
        f.set('selresult','on'); f.set('selresultshow','all')
    rect('core',0,bottom,R,top-bottom)
    rect('pmlr',R,bottom,pml,top-bottom)
    rect('pmlb',0,bottom-pml,R,pml)
    rect('pmlt',0,top,R,pml)
    rect('pmlbr',R,bottom-pml,pml,pml)
    rect('pmltr',R,top,pml,pml)
    g=cfg['geometry']
    rect('substrate',0,-g['substrate_thickness_nm']*1e-9,g['substrate_radius_nm']*1e-9,g['substrate_thickness_nm']*1e-9)
    rings=parse_pattern(g['binary_pattern'],g['cell_width_nm']*1e-9)
    for ring in rings:
        rect(f"ring{ring['index']}",ring['inner_radius_m'],0,ring['width_m'],g['ring_height_nm']*1e-9)
    geom.run()
    def union(tag,inputs):
        if inputs:
            c.selection().create(tag,'Union'); c.selection(tag).set('entitydim',JInt(2))
            c.selection(tag).set('input',inputs)
        else:
            c.selection().create(tag,'Explicit'); c.selection(tag).geom('geom1',2); c.selection(tag).set(JArray(JInt)([]))
    union('pml_domains',[f'geom1_{tag}_dom' for tag in ('pmlr','pmlb','pmlt','pmlbr','pmltr')])
    union('ring_domains',[f"geom1_ring{ring['index']}_dom" for ring in rings])
    union('physical_domains',['geom1_core_dom'])
    # Finite substrate is entirely inside the homogeneous embedding medium;
    # every PML is homogeneous. Its Fresnel fields are solved as scattering.
    c.coordSystem().create('pml1','PML')
    c.coordSystem('pml1').selection().named('pml_domains')
    c.coordSystem('pml1').set('ScalingType','Cylindrical')
    c.coordSystem('pml1').set('wavelengthSourceType','userDefined')
    c.coordSystem('pml1').set('typicalWavelength',f"lambda0/{cfg['materials']['incident_n']}")
    def material(tag,n,k,selection=None):
        c.material().create(tag,'Common'); mat=c.material(tag)
        if selection: mat.selection().named(selection)
        else: mat.selection().all()
        mat.propertyGroup('def').set('relpermittivity',str((complex(n,-k))**2).replace('j','i'))
        mat.propertyGroup('def').set('relpermeability','1')
        mat.propertyGroup('def').set('electricconductivity','0[S/m]')
    mat=cfg['materials']
    material('background',mat['incident_n'],0)
    material('substrate_mat',mat['substrate_n'],mat['substrate_k'],'geom1_substrate_dom')
    if rings: material('rings_mat',mat['ring_n'],mat['ring_k'],'ring_domains')
    c.physics().create('ewfd','ElectromagneticWavesFrequencyDomain','geom1')
    p=c.physics('ewfd')
    p.prop('ShapeProperty').set('order_electricfield',str(cfg['simulation'].get('electric_field_order',2)))
    p.prop('components').set('components','threecomponent')
    p.prop('outofplanewavenumber').set('mFloquet','mode_m')
    p.prop('BackgroundField').set('SolveFor','scatteredField')
    p.prop('BackgroundField').set('WaveType','userdef')
    p.prop('BackgroundField').set('Eb',comsol_background_expressions(cfg))
    p.feature('wee1').set('DisplacementFieldModel','RelativePermittivity')
    # Default PEC terminates only the outer PML boundary; automatic axis feature retained.
    # Material continuity is the natural condition of the conforming union geometry.
    c.mesh().create('mesh1'); mesh=c.mesh('mesh1')
    sim=cfg['simulation']; lam=cfg['illumination']['wavelength_nm']*1e-9
    def hmaterial(n,k):
        return material_mesh_size(lam,n,k,sim['elements_per_wavelength'],sim['min_feature_elements'],sim['mesh_scale'])*sim.get('mesh_order_factor',1.)
    h_air=hmaterial(mat['incident_n'],0)
    h_sub=hmaterial(mat['substrate_n'],mat['substrate_k'])
    min_feature=min(g['cell_width_nm'],g['ring_height_nm'])*1e-9
    h_ring=min(hmaterial(mat['ring_n'],mat['ring_k']),min_feature/sim['min_feature_elements']*sim['mesh_scale'])
    mesh.feature('size').set('custom','on'); mesh.feature('size').set('hmax',h_air)
    mesh.feature('size').set('hmin',min(h_ring,h_sub,h_air)/5)
    mesh.feature('size').set('hgrad',1.25)
    mesh.create('map_pml','Map'); mesh.feature('map_pml').selection().named('pml_domains')
    mesh.feature('map_pml').create('size1','Size')
    size=mesh.feature('map_pml').feature('size1'); size.set('custom','on'); size.set('hmax',min(h_air,pml/sim['pml_layers'])); size.set('hmaxactive',True)
    mesh.create('tri','FreeTri'); mesh.feature('tri').selection().named('physical_domains')
    for tag,selection,h in [('subsize','geom1_substrate_dom',h_sub),('ringsize','ring_domains',h_ring)]:
        if tag=='ringsize' and not rings: continue
        mesh.feature('tri').create(tag,'Size'); sz=mesh.feature('tri').feature(tag)
        sz.selection().named(selection); sz.set('custom','on'); sz.set('hmax',h); sz.set('hmaxactive',True)
        sz.set('hmin',h/5); sz.set('hminactive',True); sz.set('hgrad',1.2)
    j.study().create('std1'); j.study('std1').create('freq','Frequency')
    j.study('std1').feature('freq').set('plist','c_const/lambda0')
    model.save(out/'SOL_built.mph')
    mesh.run()
    stats={'domains':int(geom.getNDomains()),'mesh_elements':int(mesh.getNumElem()),
           'electric_field_order':sim.get('electric_field_order',2),'mesh_order_factor':sim.get('mesh_order_factor',1.),
           'h_air_m':h_air,'h_substrate_m':h_sub,'h_ring_m':h_ring,
           'named_domain_selections':{name:[int(v) for v in c.selection(name).entities()] for name in ['physical_domains','pml_domains','ring_domains','geom1_substrate_dom']},
           'PML':'Cylindrical automatic radial and axial stretching, mapped mesh; homogeneous exterior'}
    write_json(out/'mesh_info.json',stats)
    model.save(out/'SOL_pre_solve.mph')
    return model
