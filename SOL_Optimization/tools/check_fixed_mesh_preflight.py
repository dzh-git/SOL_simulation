"""ONE bounded disk100 common-mesh preflight. This tool never calls a solver.

The shared CAD/mesh extends to 1um. EWFD selects only z>=-500nm or z>=-1um;
the extra lower domain in the 500nm model is explicitly inactive. A seed mesh
is generated once, then loaded twice without any mesh rebuild. This separates
effective substrate/port depth from discretization changes in the common part.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solopt.configuration import load_config, write_json
from solopt.comsol_backend.mesh_identity import MeshSnapshot, compare_meshes
from solopt.comsol_backend.worker import new_run


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_config(cfg, depth):
    s, g, p, r = (cfg[k] for k in ('comsol', 'geometry', 'physics', 'resources'))
    expected = [(g['period_um'], .15), (g['cell_width_nm'], 50.), (g['ring_height_nm'], 150.),
                (p['wavelength_nm'], 405.), (p['incident_n'], 1.), (p['substrate_n'], 2.544217266837),
                (p['ring_n'], 2.544217266837), (p['substrate_kappa'], 0.), (p['ring_kappa'], 0.),
                (s['substrate_depth_nm'], depth), (s['air_height_nm'], 250.)]
    if depth not in (500, 1000) or any(not np.isclose(a,b,rtol=1e-12,atol=1e-14) for a,b in expected):
        raise ValueError('Only the specified 150nm disk100, 500/1000nm depth case is permitted')
    if s['reference3d_order'] != 2 or s['reference3d_excitation'] != 'periodic_ports':
        raise ValueError('Second-order full-field periodic ports required')
    if r['max_worker_rss_gb'] > 5.5 or r['reserve_ram_gb'] < 1.5:
        raise ValueError('Keep RSS<=5.5GB and available RAM>=1.5GB')
    if p['direction'] != '-z' or p['polarization'] != 'x':
        raise ValueError('Normal downward x polarization required')


def sweep_controls(geometric_model):
    """COMSOL exposes different controls for CAD and mesh-owned geometry."""
    result={'element':'prism','sweeppath':'straight','targetmesh':'rigid'}
    if str(geometric_model).startswith('geom/'):
        result['smoothcontrol']='off'
    elif str(geometric_model)=='':
        result['remeshsourceface']='off'
    else:
        raise ValueError('Unsupported geometric model for this bounded sweep')
    return result


def read_native_data(path):
    """Read COMSOL's comment-annotated native text mesh, retaining all nodes."""
    lines = Path(path).read_text(encoding='utf8').splitlines()
    def find(pattern, start=0):
        for i in range(start, len(lines)):
            if re.search(pattern, lines[i], re.I): return i
        raise ValueError(f'Native mesh marker missing: {pattern}')
    def number(i): return int(lines[i].split('#')[0].strip().split()[0])
    def rows(start, count, cast):
        result=[]; i=start
        while len(result)<count and i<len(lines):
            body=lines[i].split('#')[0].strip();i+=1
            if body:result.append([cast(v) for v in body.split()])
        if len(result)!=count: raise ValueError('Truncated native mesh array')
        return np.asarray(result),i
    i=find(r'number of mesh (vertices|points)'); count=number(i)
    i=find(r'#\s*Mesh (vertex|point) coordinates',i)
    points,pos=rows(i+1,count,float)
    i=find(r'number of element types',pos); ntypes=number(i); pos=i+1; blocks={};entities={}
    for _ in range(ntypes):
        i=find(r'#\s*type name',pos); kind=lines[i].split('#')[0].split()[-1]
        i=find(r'number of (vertices|nodes) per element',i); arity=number(i)
        i=find(r'number of elements\s*$',i); nelem=number(i)
        i=find(r'#\s*Elements\s*$',i); cells,pos=rows(i+1,nelem,int)
        cells=cells.reshape(nelem,arity).astype(np.int64)
        i=find(r'number of geometric entity indices',pos); nentities=number(i)
        i=find(r'#\s*Geometric entity indices',i); entity,pos=rows(i+1,nentities,int)
        blocks[kind]=cells;entities[kind]=entity.ravel().astype(int)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Expected finite three-dimensional native nodes')
    if any(np.any(c<0) or np.any(c>=len(points)) for c in blocks.values()):
        raise ValueError('Native mesh indices must be zero-based and in range')
    return points,blocks,entities


def normalized_kind(kind, count):
    # Actual export type spellings are recorded; normalization uses type+arity.
    base=kind.removesuffix('2')
    quadratic={('edg',3):'edg2',('tri',6):'tri2',('tet',10):'tet2',('quad',9):'quad2'}
    return quadratic.get((base,count),kind)


def compact_snapshot(points, blocks):
    blocks={k:v for k,v in blocks.items() if len(v)}
    if not blocks:raise ValueError('No selected mesh elements')
    used=np.unique(np.concatenate([v.ravel() for v in blocks.values()]))
    remap=np.full(len(points),-1,dtype=int);remap[used]=np.arange(len(used))
    return MeshSnapshot(points[used],{k:remap[v] for k,v in blocks.items()})


def read_native_upper(path, *, z_min_m=-250e-9):
    points,raw,_=read_native_data(path);blocks={}; z=points[:,2]; tol=1e-15
    for kind,cells in raw.items():
        if not len(cells):continue
        zz=z[cells]; below=zz.min(axis=1)<z_min_m-tol;above=zz.max(axis=1)>z_min_m+tol
        if np.any(below&above):raise ValueError('Native elements cross the fixed upper partition')
        kept=cells[~below]
        if len(kept):blocks[normalized_kind(kind,cells.shape[1])]=kept
    if not len(blocks.get('tet2',[])):
        raise ValueError('No complete quadratic tetrahedra: corner-only data is insufficient')
    snap=compact_snapshot(points,blocks)
    info={'native_nodes':len(points),'native_blocks':{k:{'elements':len(v),'nodes_per_element':v.shape[1]} for k,v in raw.items()},
          'upper_nodes':len(snap.points_m),'upper_elements':{k:len(v) for k,v in snap.elements.items()},
          'quadratic_tetrahedra':len(blocks['tet2']),'z_min_m':z_min_m}
    return snap,info


def corner_snapshot(mesh, z_min=-250e-9):
    points=np.asarray(mesh.getVertex(),float).T; blocks={}
    for t in mesh.getTypes():
        kind=str(t);cells=np.asarray(mesh.getElem(kind),int).T
        if not len(cells):continue
        z=points[cells,2]
        if np.any((z.min(axis=1)<z_min-1e-15)&(z.max(axis=1)>z_min+1e-15)):
            raise ValueError('Mesh cells cross the intended fixed plane')
        blocks[kind]=cells[z.min(axis=1)>=z_min-1e-15]
    return compact_snapshot(points,blocks)


def periodic_geometry_check(path, axis, bottom):
    points,raw,_=read_native_data(path); blocks=[];width=150e-9;tol=1e-15
    for sign in (-1,1):
        chosen={}
        for kind,cells in raw.items():
            base=kind.removesuffix('2')
            if base not in ('tri','quad'):continue
            xyz=points[cells]
            mask=(np.max(np.abs(xyz[:,:,axis]-sign*width/2),axis=1)<tol)&(xyz[:,:,2].min(axis=1)>=bottom-tol)
            if mask.any():chosen[normalized_kind(kind,cells.shape[1])]=cells[mask]
        moved=points.copy();moved[:,axis]-=sign*width/2
        blocks.append(compact_snapshot(moved,chosen))
    return compare_meshes(blocks[0],blocks[1])


def inspect_retained_mesh(out):
    """Pure postprocessing: audit actual axial layers and draw a mesh side face."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    out=Path(out);points,blocks,entities=read_native_data(out/'seed_quadratic.mphtxt')
    corners=points[blocks['prism2'][:,:6]]
    levels=np.unique(np.round(corners[:,:,2].ravel()*1e9,10));steps=np.diff(levels)
    counts={str(int(e)):int(np.count_nonzero(entities['prism2']==e)) for e in np.unique(entities['prism2'])}
    xy_error=float(np.max(np.abs(corners[:,:3,:2]-corners[:,3:,:2])))
    if len(levels)!=31 or not np.allclose(steps,25,rtol=0,atol=1e-8) or xy_error>=1e-15:
        raise ValueError('Actual lower mesh does not contain the required straight 25nm layers')
    files=['seed_quadratic.mphbin','depth_500_quadratic.mphbin','depth_1000_quadratic.mphbin']
    hashes={name:sha(out/name) for name in files}
    if len(set(hashes.values()))!=1:raise ValueError('Native binary meshes differ')
    audit={'source':'COMSOL native quadratic mesh; pure Python postprocessing, no FEM fields',
           'corner_axial_levels_nm':levels.tolist(),'axial_step_min_nm':float(steps.min()),'axial_step_max_nm':float(steps.max()),
           'prisms_per_domain':counts,'prism_vertical_column_max_xy_difference_m':xy_error,
           'binary_mesh_export_sha256':hashes,'new_solves':0}
    write_json(out/'axial_step_audit.json',audit)
    fig,axes=plt.subplots(1,2,figsize=(7.8,7),sharex=True,sharey=True)
    for ax,depth in zip(axes,(500,1000)):
        segments=[];colors=[]
        for kind,cells in blocks.items():
            if kind not in ('tri2','quad2'):continue
            mask=np.max(np.abs(points[cells,1]+75e-9),axis=1)<1e-15
            order=[0,3,1,5,2,4,0] if kind=='tri2' else [0,4,1,7,3,8,2,5,0]
            for cell in cells[mask]:
                xyz=points[cell];poly=xyz[order][:,[0,2]]*1e9
                segments.extend(np.stack([poly[:-1],poly[1:]],axis=1))
                color='#245bb0' if xyz[:,2].min()>=-depth*1e-9-1e-15 else '#c8c8c8'
                colors.extend([color]*(len(poly)-1))
        ax.add_collection(LineCollection(segments,colors=colors,linewidths=.38))
        for z in (-250,-500,-1000):ax.axhline(z,color='#bd6d17',lw=.7,ls='--')
        ax.set_xlim(-82,82);ax.set_ylim(-1030,425);ax.set_aspect('equal');ax.set_xticks([-75,75]);ax.set_xlabel('x (nm)')
        ax.set_title(f'{depth} nm active substrate\nblue: active; gray: inactive',fontsize=10)
    axes[0].set_ylabel('z (nm)')
    fig.suptitle('Same retained COMSOL quadratic mesh: y = -75 nm side face',fontsize=11)
    fig.text(.5,.015,'Mesh geometry only. The disk lies inside the cell; no fields or solves.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.94]);fig.savefig(out/'mesh_boundary.png',dpi=180);plt.close(fig)
    return audit


def build_common_seed(model,cfg,out):
    from jpype import JInt,JArray
    j=model.java;j.modelPath(str(out.resolve()));j.label('common_seed.mph')
    for key,value in {'lambda0':'405[nm]','E0':'1','na':'1','ng':'2.544217266837','k0':'2*pi/lambda0'}.items():j.param().set(key,value)
    j.component().create('comp1',True);c=j.component('comp1');c.geom().create('geom1',3);g=c.geom('geom1');g.lengthUnit('m')
    width=150e-9;top=400e-9
    for tag,lo,hi in [('air',0.,top),('subupper',-250e-9,0.),('submid',-500e-9,-250e-9),('subdeep',-1000e-9,-500e-9)]:
        g.create(tag,'Block');node=g.feature(tag);node.set('pos',[-width/2,-width/2,lo]);node.set('size',[width,width,hi-lo]);node.set('selresult','on')
    g.create('disk','Cylinder');disk=g.feature('disk');disk.set('r',50e-9);disk.set('h',150e-9);disk.set('pos',[0.,0.,0.]);disk.set('selresult','on');g.run()
    model.save(out/'geometry_checkpoint.mph')
    if int(g.getNDomains())!=5:raise ValueError('Expected air, disk and three separate GaN domains')
    def ids(tag):return list(map(int,c.selection('geom1_'+tag+'_dom').entities()))
    domains={tag:ids(tag) for tag in ('air','disk','subupper','submid','subdeep')}
    all_ids=set(range(1,int(g.getNDomains())+1));gan=set(sum([domains[t] for t in ('disk','subupper','submid','subdeep')],[]))
    air=sorted(all_ids-gan)
    if not air or any(len(domains[t])!=1 for t in ('disk','subupper','submid','subdeep')):raise ValueError('Unexpected material/domain partition')
    domains['air_actual']=air
    def explicit(tag,dimension,values):
        c.selection().create(tag,'Explicit');node=c.selection(tag);node.geom('geom1',JInt(dimension));node.set(JArray(JInt)(values))
    upper=sorted(set(air+domains['disk']+domains['subupper']));explicit('mesh_upper',3,upper)
    for tag,values,index in [('air_material',air,'1'),('gan_material',sorted(gan),'2.544217266837')]:
        c.material().create(tag,'Common');mat=c.material(tag);mat.selection().set(JArray(JInt)(values))
        mat.propertyGroup('def').set('relpermittivity',str(float(index)**2));mat.propertyGroup('def').set('relpermeability','1');mat.propertyGroup('def').set('electricconductivity','0[S/m]')
    def box(tag,dim,lo,hi,axis=None,sign=None):
        c.selection().create(tag,'Box');sel=c.selection(tag);sel.set('entitydim',JInt(dim));sel.set('condition','inside');tol=1e-14
        for ax in ('x','y'):sel.set(ax+'min',-width/2-tol);sel.set(ax+'max',width/2+tol)
        sel.set('zmin',lo-tol);sel.set('zmax',hi+tol)
        if axis is not None:sel.set(axis+'min',sign*width/2-tol);sel.set(axis+'max',sign*width/2+tol)
        return list(map(int,sel.entities()))
    faces={}
    for label,z in [('cut',-250e-9),('mid',-500e-9),('deep',-1000e-9)]:
        result=box('face_'+label,2,z,z)
        if len(result)!=1:raise ValueError('Expected one complete square sweep interface')
        faces[label]=result[0]
    c.mesh().create('mesh1');mesh=c.mesh('mesh1');size=mesh.feature('size');size.set('custom','on');size.set('hmax',405e-9/8*1.5);size.set('hmin',2.5e-9);size.set('hgrad',1.3)
    for axis in ('x','y'):
        for sign,side in [(-1,'low'),(1,'high')]:box('mesh_'+axis+'_'+side,2,-250e-9,top,axis,sign)
        mesh.create('identical_'+axis,'IdenticalMesh');same=mesh.feature('identical_'+axis);same.set('dimension',JInt(2))
        same.selection('group1').named('mesh_'+axis+'_low');same.selection('group2').named('mesh_'+axis+'_high')
    mesh.create('upper_tet','FreeTet');tet=mesh.feature('upper_tet');tet.selection().named('mesh_upper')
    for tag,selection,hmax in [('gan_size','geom1_subupper_dom',405e-9/2.544217266837/8*1.5),('disk_size','geom1_disk_dom',12.5e-9)]:
        tet.create(tag,'Size');node=tet.feature(tag);node.selection().named(selection);node.set('custom','on');node.set('hmax',hmax);node.set('hmaxactive',True);node.set('hmin',hmax/5);node.set('hminactive',True)
    for tag,domain,source,target,layers in [('sweep_mid','submid','cut','mid',10),('sweep_deep','subdeep','mid','deep',20)]:
        mesh.create(tag,'Sweep');sweep=mesh.feature(tag);sweep.selection().geom(JInt(3)).set(JArray(JInt)(domains[domain]))
        for prop,face in [('sourceface',source),('targetface',target)]:sweep.selection(prop).geom(JInt(2)).set(JArray(JInt)([faces[face]]))
        for prop,value in sweep_controls(mesh.geometricModel()).items():sweep.set(prop,value)
        sweep.create('axial','Distribution');dist=sweep.feature('axial');dist.selection().geom(JInt(3)).set(JArray(JInt)(domains[domain]));dist.set('type','predefined');dist.set('elemcount',JInt(layers));dist.set('elemratio',1.);dist.set('method','arithmetic')
    write_json(out/'geometry_plan.json',{'domains':domains,'upper':upper,'faces':faces,'upper_cut_m':-250e-9,'axial_step_m':25e-9,'layers':[10,20],'pattern':'100','mesh_only':True})
    model.save(out/'before_mesh.mph');print('Building upper tetrahedra',flush=True);mesh.run('upper_tet');before=corner_snapshot(mesh)
    print('Building lower swept blocks',flush=True);mesh.run('sweep_deep');after=corner_snapshot(mesh);check=compare_meshes(before,after)
    write_json(out/'upper_before_after_sweep.json',check)
    if not check['identical']:raise ValueError('Sweep changed upper mesh')
    mesh.lockMesh();model.save(out/'common_seed.mph')
    stats={'domains':int(g.getNDomains()),'vertices':int(mesh.getNumVertex()),'elements':{str(t):int(mesh.getNumElem(str(t))) for t in mesh.getTypes()},'locked':bool(mesh.isLocked()),'new_solves':0}
    write_json(out/'mesh_statistics.json',stats)
    return model,domains,stats


def export_native(mesh,path):
    mesh.export().set('nativequadratic','on');mesh.export().set('geominfo','on');mesh.export(str(path))
    return {'path':path.name,'sha256':sha(path),'bytes':path.stat().st_size}


def configure_variant(model,cfg,domains,depth,out):
    from jpype import JInt,JArray
    from solopt.comsol_backend.ports import install_periodic_ports
    c=model.java.component('comp1');g=c.geom('geom1');width=150e-9;top=400e-9;bottom=-depth*1e-9;tol=1e-14
    all_ids=set(range(1,int(g.getNDomains())+1));inactive=set(domains['subdeep']) if depth==500 else set();active=sorted(all_ids-inactive)
    c.selection().create('physical_domains','Explicit');c.selection('physical_domains').geom('geom1',JInt(3));c.selection('physical_domains').set(JArray(JInt)(active))
    c.selection().create('inactive_domains','Explicit');c.selection('inactive_domains').geom('geom1',JInt(3));c.selection('inactive_domains').set(JArray(JInt)(sorted(inactive)))
    for axis in ('x','y'):
        for sign,side in [(-1,'low'),(1,'high')]:
            tag=axis+'_'+side;c.selection().create(tag,'Box');node=c.selection(tag);node.set('entitydim',JInt(2));node.set('condition','inside')
            for ax in ('x','y'):node.set(ax+'min',-width/2-tol);node.set(ax+'max',width/2+tol)
            node.set('zmin',bottom-tol);node.set('zmax',top+tol);node.set(axis+'min',sign*width/2-tol);node.set(axis+'max',sign*width/2+tol)
        c.selection().create('periodic_'+axis,'Union');c.selection('periodic_'+axis).set('entitydim',JInt(2));c.selection('periodic_'+axis).set('input',[axis+'_low',axis+'_high'])
    c.physics().create('ewfd','ElectromagneticWavesFrequencyDomain','geom1');ewfd=c.physics('ewfd');ewfd.selection().named('physical_domains');ewfd.prop('ShapeProperty').set('order_electricfield','2')
    ewfd.feature('wee1').set('DisplacementFieldModel','RelativePermittivity')
    for axis in ('x','y'):
        ewfd.create('pc'+axis,'PeriodicCondition',2);pc=ewfd.feature('pc'+axis);pc.selection().named('periodic_'+axis);pc.set('PeriodicType','Floquet');pc.set('Floquet_source','UserDefined');pc.set('kFloquet',['0','0','0'])
    stats={'dimension':3,'width_m':width,'top_m':top,'bottom_m':bottom};ports=install_periodic_ports(model,cfg,stats,'100')
    actual_active=set(map(int,ewfd.selection().entities()))
    if actual_active!=set(active) or actual_active&inactive:raise ValueError('EWFD domain activation mismatch')
    ownership={tag:list(map(int,c.material(tag).selection().entities())) for tag in ('air_material','gan_material')}
    if set(ownership['air_material'])&set(ownership['gan_material']) or set(sum(ownership.values(),[]))!=all_ids:raise ValueError('Material partition mismatch')
    selections={tag:list(map(int,c.selection(tag).entities())) for tag in ('x_low','x_high','y_low','y_high','inputport_face','outputport_face')}
    adjacent={tag:{str(face):list(map(int,g.getAdj(JInt(2),JInt(3),JInt(face)))) for face in faces} for tag,faces in selections.items()}
    for tag,faces in adjacent.items():
        if not faces or any(not (set(values)&actual_active) for values in faces.values()):raise ValueError('Boundary touches no active physical domain')
    lower=next(iter(adjacent['outputport_face'].values()))
    if depth==500 and set(lower)!=set(domains['submid']+domains['subdeep']):raise ValueError('500nm port must separate active middle and inactive lower GaN')
    if depth==1000 and set(lower)!=set(domains['subdeep']):raise ValueError('1000nm port must terminate the deepest active GaN domain')
    mesh=c.mesh('mesh1');exports=[export_native(mesh,out/f'depth_{depth}_quadratic.mphtxt'),export_native(mesh,out/f'depth_{depth}_quadratic.mphbin')]
    upper,high=read_native_upper(out/f'depth_{depth}_quadratic.mphtxt')
    periodic={axis:periodic_geometry_check(out/f'depth_{depth}_quadratic.mphtxt',i,bottom) for i,axis in enumerate(('x','y'))}
    if not all(row['identical'] for row in periodic.values()):raise ValueError('Quadratic periodic boundary meshes differ')
    j=model.java
    if len(list(j.sol().tags())) or len(list(j.study().tags())):raise ValueError('Mesh-only variants must have no solver or study sequence')
    destination=out/f'depth_{depth}_mesh_only.mph';model.save(destination)
    report={'depth_nm':depth,'physical_domains':active,'inactive_domains':sorted(inactive),'materials':ownership,'boundary_selections':selections,'boundary_adjacency':adjacent,
        'field_order':str(ewfd.prop('ShapeProperty').getString('order_electricfield')),'ports':ports,'quadratic_export':exports,'high_order_geometry':high,
        'periodic_geometry':periodic,'mesh_locked':bool(mesh.isLocked()),'model':destination.name,'model_sha256':sha(destination),'solver_sequences':[],'study_sequences':[],
        'power_or_field_validation':None,'new_solves':0,'production_authorized':False}
    write_json(out/f'depth_{depth}_audit.json',report)
    return upper,report


def worker(request_path):
    from solopt.comsol_backend.model import start_server
    request=json.loads(Path(request_path).read_text(encoding='utf8'));out=Path(request['out']);cfgs=request['configs'];client=server=model=None
    try:
        for key,cfg in cfgs.items():validate_config(cfg,int(key))
        client,server=start_server(cfgs['1000']);model=client.create('FixedMeshSeed')
        model,domains,stats=build_common_seed(model,cfgs['1000'],out)
        exports=[export_native(model.java.component('comp1').mesh('mesh1'),out/'seed_quadratic.mphtxt'),export_native(model.java.component('comp1').mesh('mesh1'),out/'seed_quadratic.mphbin')]
        seed_upper,seed_info=read_native_upper(out/'seed_quadratic.mphtxt');seed_hash=sha(out/'common_seed.mph');client.remove(model);model=None
        uppers=[];audits=[]
        for depth in (500,1000):
            print('Configuring depth',depth,'without mesh rebuild',flush=True);model=client.load(out/'common_seed.mph')
            upper,audit=configure_variant(model,cfgs[str(depth)],domains,depth,out);check=compare_meshes(seed_upper,upper)
            audit['upper_vs_seed']=check;write_json(out/f'depth_{depth}_audit.json',audit)
            if not check['identical']:raise ValueError('Variant upper physical quadratic nodes/connectivity differ from seed')
            uppers.append(upper);audits.append(audit);client.remove(model);model=None
        comparison=compare_meshes(*uppers);native_equal=len({exports[0]['sha256'],*[a['quadratic_export'][0]['sha256'] for a in audits]})==1
        preserved=sha(out/'common_seed.mph')==seed_hash
        result={'status':'passed_mesh_only' if comparison['identical'] and native_equal and preserved else 'failed_mesh_only',
            'route':'one common partitioned mesh; inactive lower domain for 500nm','mesh':stats,'seed_model':'common_seed.mph','seed_model_sha256':seed_hash,'seed_preserved':preserved,
            'seed_exports':exports,'seed_high_order_geometry':seed_info,'upper_quadratic_comparison':comparison,'full_quadratic_native_exports_byte_identical':native_equal,
            'audits':[f'depth_{d}_audit.json' for d in (500,1000)],'new_solves':0,'future_solve_eligible':bool(comparison['identical'] and native_equal and preserved),'production_authorized':False}
        write_json(out/'preflight_result.json',result)
        if result['status']!='passed_mesh_only':raise ValueError('Final mesh identity gate failed')
    except Exception as error:
        write_json(out/'failure.json',{'type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc(),'new_solves':0})
        if model is not None:
            try:model.save(out/'model_failed_preflight.mph')
            except Exception:pass
        raise
    finally:
        if client is not None:client.disconnect()
        if server is not None:server.stop()


def guarded_run(out,request):
    samples=[];aborted=None;started=time.monotonic()
    with (out/'console.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(request)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        while proc.poll() is None:
            elapsed=time.monotonic()-started;rss=0
            try:
                for child in [psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True):
                    try:rss+=child.memory_info().rss
                    except psutil.Error:pass
            except psutil.Error:pass
            available=psutil.virtual_memory().available;samples.append([elapsed,rss,available])
            if rss>5.5e9 or available<1.5e9 or elapsed>1200:
                aborted='resource_or_time_limit'
                try:
                    for child in reversed(psutil.Process(proc.pid).children(recursive=True)):
                        try:child.kill()
                        except psutil.Error:pass
                    proc.kill()
                except psutil.Error:pass
                break
            time.sleep(.5)
        proc.wait()
    np.savetxt(out/'resources.csv',samples,delimiter=',',header='seconds,tree_RSS_bytes,system_available_bytes')
    execution={'exit_code':proc.returncode,'aborted':aborted,'seconds':time.monotonic()-started,'sampled_peak_RSS_bytes':max((s[1] for s in samples),default=0),'minimum_system_available_bytes':min((s[2] for s in samples),default=0),
               'limits':{'max_tree_RSS_bytes':5.5e9,'min_system_available_bytes':1.5e9,'max_seconds':1200},'new_solves':0}
    write_json(out/'execution.json',execution)
    if proc.returncode or aborted:raise RuntimeError(f'Preflight failed and preserved: {out}')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--_worker');parser.add_argument('--inspect-dir',help='Pure postprocessing of an explicit retained preflight; never starts COMSOL');args=parser.parse_args()
    if args._worker:worker(args._worker);return
    if args.inspect_dir:inspect_retained_mesh(Path(args.inspect_dir));return
    cfgs={str(depth):load_config(ROOT/f'configs/depth_disk_{depth}nm_lowmem.json') for depth in (500,1000)}
    for key,cfg in cfgs.items():validate_config(cfg,int(key))
    active=[p.pid for p in psutil.process_iter(['name']) if 'comsol' in (p.info['name'] or '').lower()]
    if active:raise RuntimeError(f'COMSOL exclusive session unavailable: {active}')
    if psutil.virtual_memory().available<1.5e9:raise MemoryError('System RAM reserve not available')
    out=new_run(ROOT/'results','fixed_mesh_preflight');write_json(out/'request.json',{'out':str(out),'configs':cfgs,'pattern':'100','mesh_only':True,'new_solves':0})
    import shutil
    for source in (Path(__file__),ROOT/'solopt/comsol_backend/mesh_identity.py'):
        shutil.copy2(source,out/(source.stem+'_at_attempt.py'))
    print('Run:',out,flush=True);guarded_run(out,out/'request.json');print('Mesh-only evidence:',out,flush=True)


if __name__=='__main__':main()
