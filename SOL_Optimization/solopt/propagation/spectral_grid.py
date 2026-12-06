"""Fill sparse integer diffraction orders into FFT bins and evaluate via CZT."""
from types import SimpleNamespace
import numpy as np
import psutil
from .periodic import PeriodicPropagator,_target_axis
from scipy.fft import next_fast_len


def czt_order_fields(spectrum,target_depth_m,x_m,y_m,shape=None):
    x,y=_target_axis(x_m,'x_m'),_target_axis(y_m,'y_m')
    depth=float(target_depth_m)-spectrum.source_depth_m
    if not np.isfinite(depth) or depth<0:raise ValueError('Target depth must not precede source depth')
    raw=np.stack([spectrum.qx,spectrum.qy],axis=1)*spectrum.period_m/(2*np.pi)
    orders=np.rint(raw).astype(np.int64)
    if not np.allclose(raw,orders,rtol=0,atol=2e-8):raise ValueError('CZT requires integer periodic diffraction orders')
    if len(np.unique(orders,axis=0))!=len(orders):raise ValueError('Duplicate integer diffraction orders after rounding')
    max_x,max_y=np.max(abs(orders),axis=0)
    if shape is None:ny,nx=int(2*max_y+1),int(2*max_x+1)
    else:
        if len(shape)!=2 or any(type(v)not in(int,np.int64,np.int32) or v<1 for v in shape):raise ValueError('Positive integer spectral shape required')
        ny,nx=map(int,shape)
    if nx<=2*max_x or ny<=2*max_y:raise ValueError('Spectral grid would alias retained orders')
    # The first pass retains ALL source-y rows while generating target-x;
    # estimating only input and final output misses a potentially huge mixed
    # array. Include convolution FFTs and both mixed-dimension workspaces.
    first=next_fast_len(nx+len(x)-1);second=next_fast_len(ny+len(y)-1)
    mixed=16*(3*ny*first+3*len(x)*second+3*nx*ny+2*ny*len(x))
    estimate=max(nx*ny*16*10,mixed)+len(raw)*64+len(x)*len(y)*128
    if estimate>2.8e9 or psutil.virtual_memory().available<estimate+1.5e9:
        raise MemoryError('CZT estimate must preserve1.5GB system memory')
    # The existing CZT expects FFT coefficients referred to first cell centers.
    # Convert laboratory-origin coefficients once, then place m into bin -m.
    x0=-spectrum.period_m/2+spectrum.period_m/(2*nx)
    y0=-spectrum.period_m/2+spectrum.period_m/(2*ny)
    phase=np.exp(-1j*(spectrum.beta*depth+spectrum.qx*x0+spectrum.qy*y0))
    owner=SimpleNamespace(nx=nx,ny=ny,period_m=spectrum.period_m,x_m=np.array([x0]),y_m=np.array([y0]))
    grid=np.zeros((1,ny,nx),complex);result=[]
    for field in (spectrum.E,spectrum.H):
        output=np.empty((3,len(y),len(x)),complex)
        for component in range(3):
            grid.fill(0.)
            grid[0,(-orders[:,1])%ny,(-orders[:,0])%nx]=field[component]*phase
            output[component]=PeriodicPropagator._zoom(owner,grid,x,y)[0]
        result.append(output)
    return tuple(result)
