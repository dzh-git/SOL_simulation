"""Independent saved near-field propagation; no COMSOL or local-response lookup."""
from pathlib import Path
from html import escape
import json
import numpy as np
import zipfile
from .configuration import normalized, write_json, signature
from .comsol_backend.background import Z0
from .propagation.periodic import PeriodicPropagator
from .objectives.power import disk_powers, periodic_plane_power, downward_poynting
from .response_database.store import file_hash
from .response_database.provenance import resolve_exported_model
from .resources import check_field_budget


def validate_source_contract(source, target):
    """Target sampling/depth can change; solved physics cannot be reinterpreted."""
    for section in ('physics','geometry'):
        if source[section] != target[section]:
            raise ValueError(f'Saved near-field {section} differs; a new COMSOL solve is required')
    if source['comsol']['extraction_depth_nm'] != target['comsol']['extraction_depth_nm']:
        raise ValueError('Saved near-field extraction depth differs')
    if target['target']['focal_depth_um']*1000 < source['comsol']['extraction_depth_nm']:
        raise ValueError('Target depth is upstream of the extraction plane')


def source_configuration(path):
    task_path=Path(path).resolve().parent/'task.json'
    if not task_path.is_file():
        raise ValueError('Saved near-field requires its adjacent original task.json')
    task=json.loads(task_path.read_text(encoding='utf8'))
    if task.get('kind') != 'periodic3d':
        raise ValueError('Independent propagation needs the complete3D periodic source, not a2D strip')
    return normalized(task['config'])


def _array_header(archive,key):
    with archive.open(key+'.npy') as stream:
        version=np.lib.format.read_magic(stream)
        reader={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}.get(version)
        if reader is None:
            raise ValueError('Unsupported saved array header version')
        shape,fortran,dtype=reader(stream)
    if dtype.hasobject:
        raise ValueError('Object arrays are not valid source fields')
    return shape,dtype


def preflight_saved_arrays(path,cfg,fine):
    keys=('E_fine','H_fine','x_fine_m','y_fine_m') if fine else ('E','H','x_m','y_m')
    with zipfile.ZipFile(path) as archive:
        shape,dtype=_array_header(archive,keys[0]);hshape,hdtype=_array_header(archive,keys[1])
        if shape!=hshape or len(shape)!=3 or shape[0]!=3 or min(shape[1:])<2:
            raise ValueError('Invalid source shape headers')
        if not all(np.issubdtype(value,np.complexfloating) for value in (dtype,hdtype)):
            raise ValueError('Source headers require complex E and H')
        check_field_budget(cfg,shape[1:],(cfg['propagation']['target_grid_size'],)*2)
        for key,length in zip(keys[2:],(shape[2],shape[1])):
            axis_shape,axis_dtype=_array_header(archive,key)
            if axis_shape!=(length,) or not np.issubdtype(axis_dtype,np.floating):
                raise ValueError('Source axis header differs from field shape')
        meta_shape,meta_dtype=_array_header(archive,'metadata_json')
        if int(np.prod(meta_shape or (1,)))*meta_dtype.itemsize>1024*1024:
            raise MemoryError('Source metadata exceeds1MB budget')
    return shape


def propagate_saved(path, cfg, out, fine=False):
    path=Path(path).resolve()
    source=source_configuration(path)
    validate_source_contract(source,cfg)
    task=json.loads((path.parent/'task.json').read_text(encoding='utf8'))
    preflight_saved_arrays(path,cfg,fine)
    out=Path(out)
    with np.load(path,allow_pickle=False) as data:
        metadata=json.loads(str(data['metadata_json']))
        if metadata.get('source') != 'COMSOL' or metadata.get('dimension') != 3 or metadata.get('component_basis') != 'x,y,z':
            raise ValueError('A physical Cartesian3D COMSOL total E/H source is required')
        if metadata.get('time_factor')!='exp(+i omega t)' or metadata.get('field_type')!='complex total E/H, background included exactly once':
            raise ValueError('Source time convention or total-field contract differs')
        if not np.isclose(metadata.get('extraction_depth_m',float('nan')),source['si']['extraction_depth_m'],rtol=1e-10,atol=1e-15):
            raise ValueError('Source metadata extraction depth differs from original task')
        model=resolve_exported_model(path,metadata)
        keys=('E_fine','H_fine','x_fine_m','y_fine_m') if fine else ('E','H','x_m','y_m')
        if not all(key in data for key in keys):
            raise ValueError('Requested source sampling was not exported')
        e,h,x,y=(np.asarray(data[key]) for key in keys)
    period=source['si']['period_m']
    if e.shape != h.shape or e.shape != (3,len(y),len(x)):
        raise ValueError('Source E/H dimensions and axes differ')
    for axis in (x,y):
        expected=(np.arange(len(axis))+.5)*period/len(axis)-period/2
        if not np.allclose(axis,expected,rtol=1e-10,atol=period*1e-12):
            raise ValueError('Source must use full periodic cell-center coordinates')
    index=complex(source['physics']['substrate_n'],-source['physics']['substrate_kappa'])
    operator=PeriodicPropagator(e,h,period,source['si']['wavelength_m'],index)
    size=cfg['propagation']['target_grid_size']
    half=cfg['propagation']['target_half_width_nm']*1e-9
    axis=(np.arange(size)+.5)*2*half/size-half
    distance=cfg['si']['focal_depth_m']-source['si']['extraction_depth_m']
    te,th=operator.fields(distance,axis,axis)
    pin=source['physics']['amplitude_V_per_m']**2*source['physics']['incident_n']/(2*Z0)*period**2
    metrics=disk_powers(te,th,axis,axis,cfg['si']['disk_radii_m'],pin)
    # Whole-cell propagation is used only once for a transparent power check.
    cell_e,cell_h=operator.fields(distance)
    metrics['propagated_cell_power_W']=periodic_plane_power(cell_e,cell_h,period)
    metrics['source_net_plane_power_W']=periodic_plane_power(e,h,period)
    audit_path=path.parent/'power_TM.json'
    source_audit=json.loads(audit_path.read_text(encoding='utf8')) if audit_path.is_file() else None
    result={'source':'Python vector propagation of actual COMSOL near fields',
            'source_file':str(path),'source_npz_sha256':file_hash(path),
            'original_source_model':metadata.get('source_model'),'paired_model':str(model),
            'paired_model_sha256':file_hash(model),'source_configuration_signature':signature(source),
            'source_task_signature':signature(task),'actual_solved_pattern':task.get('pattern'),
            'source_task_kind':task['kind'],'source_task_uniform':task.get('uniform',False),
            'legacy_provenance_without_embedded_model_hash':not bool(metadata.get('source_model_sha256')),
            'source_grid_shape':list(e.shape),'fine_export_used':fine,'extra_depth_m':distance,
            'target_depth_from_substrate_m':cfg['si']['focal_depth_m'],'metrics':metrics,
            'source_comsol_power_audit':source_audit,'diagnostics':operator.diagnostics,
            'valid_focus':None,'fwhm_m':None,
            'limitation':'Independent propagation does not certify source FEM accuracy, local-response reconstruction or a valid focus.'}
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'postprocessing.json',result)
    np.savez_compressed(out/'propagated_fields.npz',E=te,H=th,x_m=axis,y_m=axis,
                        metadata_json=json.dumps(result,ensure_ascii=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5.5,4.4))
    im=ax.pcolormesh(axis*1e9,axis*1e9,downward_poynting(te,th),shading='nearest')
    ax.set(xlabel='x (nm)',ylabel='y (nm)')
    fig.colorbar(im,ax=ax,label='Downward Sz (W/m²)')
    fig.tight_layout();fig.savefig(out/'propagated_flux.png',dpi=140);plt.close(fig)
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>独立矢量衍射计算</title><body style="max-width:900px;margin:30px auto;font:16px/1.6 system-ui"><h1>已保存近场的独立矢量衍射计算</h1><p>输入是真实COMSOL周期单胞复E/H；以下目标面由Python计算，不是COMSOL焦平面解。源模型精度及有效焦点仍须独立验收，焦距/FWHM未作有效性声明。</p><p>目标深度从基底上表面量起：'+str(cfg['target']['focal_depth_um'])+' μm。</p><pre>'+escape(json.dumps(metrics,ensure_ascii=False,indent=2))+'</pre><img style="max-width:100%" src="propagated_flux.png"><p><a href="postprocessing.json">源模型、校验和、能量审计和诊断</a></p></body></html>'
    (out/'propagation_report.html').write_text(html,encoding='utf8')
    result['report']=str(out/'propagation_report.html')
    return result
