"""Independent internal-current projection, diagnostic only."""
import numpy as np


def interval_matrix(target_orders,source_orders,period_m,segments):
    """Exact rectangular Fourier matrix of a piecewise constant indicator.

    Source and target bandwidths can differ: projecting the product must keep
    high source orders' contributions to retained current coefficients.
    """
    target=np.asarray(target_orders);source=np.asarray(source_orders)
    if (target.ndim!=1 or source.ndim!=1 or not target.size or not source.size
        or not np.isfinite(target).all() or not np.isfinite(source).all()
        or np.any(target!=np.round(target)) or np.any(source!=np.round(source))
        or not np.isfinite(period_m) or period_m<=0):
        raise ValueError('Finite1D integer orders and positive period required')
    difference=target[:,None]-source[None,:]
    result=np.zeros(difference.shape,complex)
    for a,b in segments:
        if not np.isfinite([a,b]).all() or b<=a:raise ValueError('Ordered finite segments required')
        fraction=(b-a)/period_m
        result+=fraction*np.sinc(difference*fraction)*np.exp(2j*np.pi*difference*(a+b)/(2*period_m))
    return result


def clipped_segments(segments,window_m):
    if window_m is None:return list(segments)
    lo,hi=window_m
    if not np.isfinite([lo,hi]).all() or hi<=lo:raise ValueError('Finite increasing window required')
    return [(max(a,lo),min(b,hi)) for a,b in segments if min(b,hi)>max(a,lo)]


def _rcwa_state(s,z_edges_m):
    edges=np.asarray(z_edges_m,float)
    if (edges.ndim!=1 or edges.size<2 or not np.isfinite(edges).all() or np.any(np.diff(edges)<=0)
        or edges[0]<-1e-18 or edges[-1]>s.height_m+1e-18):
        raise ValueError('Finite increasing cell edges within the relief required')
    center=(edges[:-1]+edges[1:])/2;dz=np.diff(edges)
    kb=s.k0*s._beta[:,None]
    average=np.sinc(kb*dz[None,:]/(2*np.pi))
    down=s._a[:,None]*np.exp(-1j*kb*(s.height_m-center))*average
    up=s._b[:,None]*np.exp(-1j*kb*center)*average
    e=np.zeros((3,len(s.orders),len(center)),complex);h=np.zeros_like(e)
    if s.polarization=='TE':
        e[1]=s._e_basis@(down+up)
        # RCWA's impedance is exported as a module constant, not a modal fit.
        from .rcwa1d import Z0
        h[0]=s._h_basis@(down-up)/Z0
        h[2]=s.q_m[:,None]/s.k0*e[1]/Z0
        normal_d=None
    else:
        from .rcwa1d import Z0
        f=s._h_basis@(down-up)
        normal_d=(s._w*s._beta)@(down+up)
        e[0]=s._e_basis@(down+up);e[2]=s._epsilon_inverse@s._q@f
        h[1]=-f/Z0
    return e,h,normal_d


def rcwa_cell_averages(solver,z_edges_m):
    """Analytic averages of all six RCWA Fourier fields in each axial cell."""
    e,h,_=_rcwa_state(solver,z_edges_m)
    return e,h


def rcwa_projected_polarization(solver,target_orders,z_edges_m,window_m=None):
    """Project the actual material-region P, then truncate to target orders.

    P is relative contrast polarization [V/m], J=+i omega epsilon0 P. The
    regional source is formed BEFORE band truncation, not by masking an
    already truncated total current. TM normal-x uses Li's normal-D rule.
    """
    s=solver
    m=interval_matrix(target_orders,s.orders,s.period_m,clipped_segments(s.segments,window_m))
    return np.einsum('mn,cnz->cmz',m,rcwa_material_current_factors(s,z_edges_m))


def rcwa_material_current_factors(s,z_edges_m):
    """Current equals material indicator times these continuous field factors.

    These are NOT Fourier coefficients of the already masked current. Their
    material Gram norm includes the mask's infinite output spectrum exactly.
    """
    e,_,dx=_rcwa_state(s,z_edges_m);g=np.zeros_like(e)
    if s.polarization=='TE':g[1]=(s.nr**2-s.na**2)*e[1]
    else:
        g[0]=(1-s.na**2/s.nr**2)*dx
        g[2]=(s.nr**2-s.na**2)*e[2]
    return g


def vie_material_current_factors(task,prediction):
    p=task['config']['physics'];ea=p['incident_n']**2;er=p['ring_n']**2
    e=prediction['internal_E_coefficients'];source=prediction['polarization_coefficients'];g=np.zeros_like(e)
    if source.shape[0]==1:g[1]=(er-ea)*e[1]
    else:
        g[0]=(1-ea/er)*(ea*e[0]+source[0]);g[2]=(er-ea)*e[2]
    return g


def material_current_errors(a,orders_a,b,orders_b,period_m,segments,z_edges_m,fixed_scale):
    """Exact x-material norm without truncating the masked output current.

    Field factors may use different bands. Pad their input bases to the
    union, then integrate f* indicator f exactly, with axial-cell weights.
    Still a cell-averaged z comparison, not pointwise corner convergence.
    """
    a,b=np.asarray(a),np.asarray(b);oa=np.asarray(orders_a);ob=np.asarray(orders_b)
    edges=np.asarray(z_edges_m,float)
    if (a.ndim!=3 or b.ndim!=3 or a.shape[0]!=b.shape[0] or a.shape[-1]!=b.shape[-1]
        or a.shape[1]!=len(oa) or b.shape[1]!=len(ob) or edges.shape!=(a.shape[-1]+1,)
        or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(edges).all() or np.any(np.diff(edges)<=0)
        or not np.isfinite(fixed_scale) or fixed_scale<=0 or len(set(oa))!=len(oa) or len(set(ob))!=len(ob)):
        raise ValueError('Compatible finite current factors and cell edges required')
    orders=np.union1d(oa,ob);aa=np.zeros((a.shape[0],len(orders),a.shape[-1]),complex);bb=np.zeros_like(aa)
    aa[:,np.searchsorted(orders,oa)]=a;bb[:,np.searchsorted(orders,ob)]=b
    gram=interval_matrix(orders,orders,period_m,segments);w=np.diff(edges)/(edges[-1]-edges[0])
    def norm(f):
        value=float(np.real(np.einsum('cmz,mn,cnz,z->',f.conj(),gram,f,w,optimize=True)))
        if not np.isfinite(value):raise ValueError('Nonfinite material Gram energy')
        if value < -1e-10*max(1e-300,float(np.linalg.norm(f)**2)):raise ValueError('Negative material Gram energy')
        return np.sqrt(max(0.,value))
    reference=norm(bb);error=norm(aa-bb)
    return {'relative_L2':float(error/reference) if reference>0 else None,
        'error_RMS_over_fixed_scale':float(error/fixed_scale),'reference_RMS_over_fixed_scale':float(reference/fixed_scale),
        'normalization':'Exact material-region Gram norm in x, no output-current band cut; axial cell averages weighted by dz'}


def vie_te_implied_cell_fields(s,z_edges_m):
    """Cell averages of TE fields implied by the saved piecewise-constant Py.

    Uses exact double source/observation-cell Green integrals. Hx average is
    [Ey(upper)-Ey(lower)]/(i k0 Z0 dz), and Hz=q Ey/(k0 Z0). This is an
    independent reconstruction of the discrete sources, not a new solve.
    """
    edges=np.asarray(z_edges_m,float);dz=np.diff(edges);center=(edges[:-1]+edges[1:])/2
    if s.polarization!='TE' or len(dz)!=s.z_cells or not np.allclose(dz,s.dz,rtol=1e-12,atol=1e-24):
        raise ValueError('Matching uniform TE source/observation cells required')
    beta=s.beta_air;b=beta[:,None,None];z=s.z_m;py=s.polarization_coefficients[0]
    r=(beta-s.beta_substrate)/(beta+s.beta_substrate)
    source_factor=2*np.sin(beta*s.dz/2)/beta
    target_average=np.sinc(beta[:,None]*dz[None,:]/(2*np.pi))
    direct=np.exp(-1j*b*abs(center[:,None]-z[None,:]))*source_factor[:,None,None]*target_average[:,:,None]
    sb=1j*beta;t=sb*s.dz
    diagonal=2/sb+2*np.expm1(-t)/(sb*sb*s.dz)
    small=abs(t)<1e-3
    if np.any(small):
        import math
        diagonal[small]=2*s.dz*sum((-t[small])**k/math.factorial(k+2) for k in range(9))
    i=np.arange(s.z_cells);direct[:,i,i]=diagonal[:,None]
    refl=np.exp(-1j*b*(center[:,None]+z[None,:]))*source_factor[:,None,None]*target_average[:,:,None]
    green=-1j*s.k0**2/(2*b)*(direct+r[:,None,None]*refl)
    ey=np.einsum('mij,mj->mi',green,py)
    zero=len(beta)//2;k=s.k0*s.na
    ey[zero]+=s.amplitude*(np.exp(1j*k*center)+s.r0*np.exp(-1j*k*center))*np.sinc(k*dz/(2*np.pi))
    edge_direct=np.exp(-1j*b*abs(edges[:,None]-z[None,:]))*source_factor[:,None,None]
    edge_refl=np.exp(-1j*b*(edges[:,None]+z[None,:]))*source_factor[:,None,None]
    edge_ey=np.einsum('mij,mj->mi',-1j*s.k0**2/(2*b)*(edge_direct+r[:,None,None]*edge_refl),py)
    edge_ey[zero]+=s.amplitude*(np.exp(1j*k*edges)+s.r0*np.exp(-1j*k*edges))
    e=np.zeros((3,len(beta),s.z_cells),complex);h=np.zeros_like(e);e[1]=ey
    h[0]=np.diff(edge_ey,axis=1)/(1j*s.k0*s.Z0*dz[None,:])
    h[2]=s.q_m[:,None]/(s.k0*s.Z0)*ey
    return e,h


def vie_region_polarization(task,prediction,window_m=None):
    """Reconstruct a VIE material-region source from saved internal unknowns.

    Its full-domain value should reproduce the independently saved P to the
    linear solve tolerance. This check diagnoses bookkeeping, not accuracy.
    """
    from ..geometry.coding import merged_rings
    cfg=task['config'];phys=cfg['physics'];g=cfg['geometry'];settings=cfg['comsol']
    dr=g['cell_width_nm']*1e-9;code=task['pattern']
    width=max(len(code),settings['supercell_cells'])*dr+2*settings['guard_nm']*1e-9
    origin=-len(code)*dr/2
    segments=[(a+origin,b+origin) for a,b in merged_rings(code,dr)]
    orders=prediction['orders'];m=interval_matrix(orders,orders,width,clipped_segments(segments,window_m))
    e=prediction['internal_E_coefficients'];source=prediction['polarization_coefficients']
    p=np.zeros_like(e)
    if source.shape[0]==1:
        p[1]=(phys['ring_n']**2-phys['incident_n']**2)*m@e[1]
    elif source.shape[0]==2:
        dx=phys['incident_n']**2*e[0]+source[0]
        p[0]=(1-phys['incident_n']**2/phys['ring_n']**2)*m@dx
        p[2]=(phys['ring_n']**2-phys['incident_n']**2)*m@e[2]
    else:raise ValueError('Expected TEy or TMx/z polarization components')
    return p


def physical_polarization(saved):
    """Expand saved TE(y)/TM(x,z) components to physical Cartesian(3,M,Nz)."""
    v=np.asarray(saved)
    if v.ndim!=3 or v.shape[0] not in (1,2):raise ValueError('TE/TM current array required')
    out=np.zeros((3,*v.shape[1:]),complex)
    if v.shape[0]==1:out[1]=v[0]
    else:out[[0,2]]=v
    return out


def project_fem_polarization(data,target_orders,period_m,contrast):
    """Integrate retained material-only FEM Gauss samples into the same space.

    Returns contrast * cell-averaged field Fourier coefficients. Use contrast
    eps_ring-eps_air for P or1 for a regional E/H diagnostic. All weights are
    SI lengths; x is divided by the FULL period, not occupied material width.
    """
    x=np.asarray(data['x_quad_m']);wx=np.asarray(data['weights_x_m'])
    edges=np.asarray(data['z_edges_m']);wz=np.asarray(data['weights_z_m'])
    zq=np.asarray(data['z_quad_m'])
    field=np.asarray(data['COMSOL_E']);dz=np.diff(edges);nz=len(dz)
    if (field.ndim!=4 or field.shape[0]!=3 or field.shape[1]!=nz or field.shape[-1]!=len(x)
        or wz.shape!=field.shape[1:3] or zq.shape!=wz.shape or wx.shape!=x.shape or np.any(dz<=0)
        or np.any(wx<=0) or np.any(wz<=0) or not np.isfinite(field).all()
        or not np.isfinite(x).all() or not np.isfinite(wx).all() or not np.isfinite(wz).all() or not np.isfinite(zq).all()
        or np.any(zq<=edges[:-1,None]) or np.any(zq>=edges[1:,None])
        or not np.isfinite(period_m) or period_m<=0 or not np.isfinite(contrast)
        or not np.allclose(wz.sum(axis=1),dz,rtol=1e-12,atol=1e-24)):
        raise ValueError('Finite physical Gauss fields, positive SI weights and valid cell sums required')
    average=np.einsum('czqx,zq->czx',field,wz)/dz[None,:,None]
    basis=np.exp(2j*np.pi*np.asarray(target_orders)[:,None]*x[None,:]/period_m)
    return contrast*np.einsum('czx,mx,x->cmz',average,basis,wx)/period_m


def current_errors(predicted,reference,z_edges_m,fixed_scale):
    """Parseval x average / height-weighted complex-vector RMS.

    Coefficients have(components,orders,z_cells). Difference metrics use the
    SAME fixed scale, not pointwise/current-dependent normalization.
    """
    a,b=np.asarray(predicted),np.asarray(reference);edges=np.asarray(z_edges_m,float)
    if (a.shape!=b.shape or a.ndim!=3 or not np.isfinite(a).all() or not np.isfinite(b).all()
        or edges.shape!=(a.shape[-1]+1,) or np.any(np.diff(edges)<=0)
        or not np.isfinite(edges).all() or not np.isfinite(fixed_scale) or fixed_scale<=0):
        raise ValueError('Matching finite coefficients, cell edges and positive fixed scale required')
    weights=np.diff(edges)/(edges[-1]-edges[0])
    def norm(v):return float(np.sqrt(np.sum(abs(v)**2*weights)))
    reference_norm=norm(b);delta=norm(a-b)
    return {'relative_L2':delta/reference_norm if reference_norm>0 else None,
            'error_RMS_over_fixed_scale':delta/fixed_scale,'reference_RMS_over_fixed_scale':reference_norm/fixed_scale,
            'component_error_RMS_over_fixed_scale':[norm((a-b)[i:i+1])/fixed_scale for i in range(a.shape[0])],
            'normalization':'Parseval across same Fourier band; axial cell-width weighted / total axial height'}
