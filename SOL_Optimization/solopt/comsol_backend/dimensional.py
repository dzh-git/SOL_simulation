"""Plans and fixed-normalization metrics for bounded diagnostic models only."""
import numpy as np
from ..geometry.coding import merged_rings


def extrusion_plan(cfg, pattern):
    s=cfg['comsol'];dr=cfg['si']['cell_width_m']
    if not pattern or set(pattern)-{'0','1'}:raise ValueError('Explicit binary strip required')
    if s.get('reference3d_excitation')!='periodic_ports':raise ValueError('Extrusion requires periodic_ports; inactive PML volumes are not meshed')
    if s.get('reference3d_mesh','standard')!='standard':raise ValueError('Extrusion requires standard mesh')
    width=max(len(pattern),s['supercell_cells'])*dr+2*s['guard_nm']*1e-9
    if width>.3000001e-6:raise ValueError('Diagnostic extrusion is limited to 0.3um')
    origin=-len(pattern)*dr/2
    return {'width_m':width,'segments_m':[(origin+a,origin+b) for a,b in merged_rings(pattern,dr)],
            'invariant_axis':'y','geometry':'centered strip extruded across the entire y period',
            'production_authorized':False}


def depth_pairs_nm(bottom_nm):
    if not np.isfinite(bottom_nm) or bottom_nm<=175:raise ValueError('Bottom must be deeper than 175nm')
    return [(float(d),float(d+75)) for d in np.arange(100.,bottom_nm-75.,100.)]


def compare_fields(actual, reference, tolerance=.005):
    a,b=np.asarray(actual),np.asarray(reference)
    if a.shape!=b.shape or a.shape[0]!=6 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Matching finite six-component E/H arrays required')
    result={}
    for name,sl in [('E',slice(0,3)),('H',slice(3,6))]:
        scale=np.linalg.norm(b[sl]);peak=np.max(np.abs(b[sl]))
        if not scale or not peak:raise ValueError('Reference vector scale must be nonzero')
        result[name+'_relative_L2']=float(np.linalg.norm(a[sl]-b[sl])/scale)
        result[name+'_global_peak_error']=float(np.max(np.abs(a[sl]-b[sl]))/peak)
    result['passed']=all(result[k+'_relative_L2']<=tolerance for k in ('E','H'))
    result['tolerance']=tolerance
    return result


def comparable_pair(a,b,width_a,width_b):
    if a.get('uniform',False) or b.get('uniform',False):
        raise ValueError('Pair requires explicit patterned geometry, uniform override is unsupported')
    kinds={a['kind'],b['kind']}
    equivalent=kinds=={'planar','extruded3d'}
    if not equivalent and a['kind']!=b['kind']:raise ValueError('Different physical geometry types')
    if (a['config']['physics']!=b['config']['physics'] or a['config']['geometry']!=b['config']['geometry']
        or a['pattern']!=b['pattern'] or not np.isclose(width_a,width_b,rtol=1e-12,atol=1e-20)):
        raise ValueError('Pair is not physically comparable')
    return equivalent
