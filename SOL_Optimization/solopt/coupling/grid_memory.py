"""Grid-only material sampling and explicit Krylov/FFT/kernel cost accounting."""
import numpy as np
from ..geometry.coding import pattern_indices,cell_count


def sample_material(cfg,code,n,subpixels=4):
    period=cfg['si']['period_m'];dr=cfg['si']['cell_width_m']
    axis=(np.arange(n)+.5)*period/n-period/2;mask=np.zeros((n,n));bits=np.array(list(code),int)
    if len(bits)!=cell_count(period,dr)or set(code)-{'0','1'}:raise ValueError('Complete radial code required')
    for iy in range(subpixels):
        for ix in range(subpixels):
            xx=axis[None,:]+((ix+.5)/subpixels-.5)*period/n
            yy=axis[:,None]+((iy+.5)/subpixels-.5)*period/n
            mask+=bits[pattern_indices(xx,yy,period,dr)]/subpixels**2
    return mask


def count_material_points(cfg,code,n,mirror,subpixels=4):
    period=cfg['si']['period_m'];dr=cfg['si']['cell_width_m'];bits=np.array(list(code),int)
    if len(bits)!=cell_count(period,dr)or set(code)-{'0','1'}:raise ValueError('Complete radial code required')
    if mirror and n%2:raise ValueError('Mirror requires even grid')
    width=n//2 if mirror else n;axis=(np.arange(width)+.5)*period/n-period/2;total=0
    for start in range(0,width,64):
        present=np.zeros((min(64,width-start),width),bool)
        for iy in range(subpixels):
            yy=axis[start:start+64,None]+((iy+.5)/subpixels-.5)*period/n
            for ix in range(subpixels):
                xx=axis[None,:]+((ix+.5)/subpixels-.5)*period/n
                present|=bits[pattern_indices(xx,yy,period,dr)]!=0
        total+=int(np.count_nonzero(present))
    return total


def memory_layout(n,nz,rank,restart,points,execution,frequency_block=2048):
    if any(type(v)!=int or v<1 for v in(n,nz,rank,restart))or type(points)!=int or points<0:
        raise ValueError('Positive grid/rank/restart and nonnegative material count required')
    if rank>nz or execution not in('expanded','projected'):raise ValueError('Valid axial rank/execution required')
    if type(frequency_block)!=int or frequency_block<1:raise ValueError('Positive frequency block required')
    unknowns=3*rank*points;vector=unknowns*16;rank_grid=3*rank*n*n*16;physical=3*nz*n*n*16
    # Integer radius classes count only, no rank/physical-current allocation.
    freq=np.rint(np.fft.fftfreq(n)*n).astype(np.int64)
    radii=len(np.unique(freq[:,None]**2+freq[None,:]**2))
    kernels=(radii*(5*rank*rank+3*rank+3)*16+n*n*8)if execution=='projected'else 3*n*n*16
    working=8*rank_grid if execution=='projected'else 9*physical
    active=min(frequency_block,n*n);nyquist=min(active,2*n-1)
    block=(5*active*rank*rank+6*nyquist*rank*rank+20*active*rank)*16 if execution=='projected'else 0
    construction=16*min(128,radii)*nz*nz*16 if execution=='projected'else 0
    krylov=vector*(restart+7);geometry=15*n*n*8
    return {'grid_xy':n,'z_cells':nz,'axial_rank':rank,'restart':restart,'material_coordinate_points':points,
        'unknowns':unknowns,'unknown_vector_bytes':vector,'GMRES_restart_plus4_lower_estimate_bytes':vector*(restart+4),
        'GMRES_basis_bytes':vector*(restart+1),'Krylov_basis_and_auxiliary_estimate_bytes':krylov,
        'GMRES_Hessenberg_bytes':16*((restart+1)*restart+3*restart+1),
        'one_full_rank_grid_bytes':rank_grid,'rank_FFT_and_action_workspace_estimate_bytes':working,
        'physical_full_vector_bytes_not_required_by_projected':physical,'unique_radius_count':radii,
        'projection_cache_estimate_bytes':kernels,'fixed_geometry_estimate_bytes':geometry,
        'frequency_block':frequency_block,'frequency_block_temporary_estimate_bytes':block,
        'kernel_construction_temporary_estimate_bytes':construction,
        'total_estimate_bytes':krylov+working+kernels+geometry+block+construction,
        'full_physical_grid_allocated':False,'execution_would_expand_physical_grid':execution=='expanded',
        'estimate_scope':'Separate conservative planning estimates, not measured peak. restart+4 is comparison lower estimate; restart+7 allows b,x,r,av,w and diagonal in addition to V. Warm x0 adds a vector. FFT allowance counts fullrank grids, not physicalnz.',
        'full160um_SOL_validated':False,'production_authorized':False}


def memory_preflight(cfg,code,n,nz,rank,restart,material_only,mirror,execution,frequency_block=2048):
    if mirror and n%2:raise ValueError('Mirror requires even grid')
    width=n//2 if mirror else n
    points=count_material_points(cfg,code,n,mirror)if material_only else width*width
    result=memory_layout(n,nz,rank,restart,points,execution,frequency_block)
    result.update(material_only=bool(material_only),mirror=bool(mirror),material_sampling_subpixels=4,
        structure_code_length=len(code),new_FEM_solves=0,new_VIE_solves=0)
    return result
