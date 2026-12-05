"""Conservative Python array/CZT budgets before large allocations."""
import psutil


def field_working_bytes(source_shape,target_shape):
    ny,nx=map(int,source_shape);ty,tx=map(int,target_shape)
    if min(ny,nx,ty,tx)<1:
        raise ValueError('Positive source/target shapes required')
    return 512*ny*nx+256*ny*tx+320*ty*tx


def check_field_budget(cfg,source_shape,target_shape):
    estimate=field_working_bytes(source_shape,target_shape)
    available=psutil.virtual_memory().available-cfg['resources']['reserve_ram_gb']*1e9
    budget=min(cfg['resources']['max_array_gb']*1e9,max(0.,available)*.8)
    if estimate>budget:
        raise MemoryError(f'Source/CZT/target working memory estimate {estimate/1e9:.3g}GB exceeds {budget/1e9:.3g}GB; use a larger machine or validated sampling')
    return estimate
