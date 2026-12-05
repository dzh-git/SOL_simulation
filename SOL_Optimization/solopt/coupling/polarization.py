"""Diagnostic radiation of known RCWA polarization; not a forward surrogate."""
import numpy as np
from scipy.special import roots_legendre


def partition_radiation(solver,window_m,x_m,z_m,quadrature_order=80):
    """Radiate known contrast polarization in a relief subregion into GaN.

    Uses the flat air/GaN interface Green tensor. Returns physical complex E.
    Actual J=+i omega epsilon0 P, where P is the relative contrast polarization
    used internally. The currents come from the COMPLETE RCWA solution; this
    is not a self-consistent block solver or a local-response model.

    TM uses Li-compatible normal polarization (1-eps_a/eps_r) Dx and tangential
    (eps_r-eps_a) Ez. Multiplying a discontinuous truncated Ex series by an
    indicator instead would introduce a second Fourier-factorization error.
    """
    x=np.asarray(x_m,float);bounds=np.asarray(window_m,float)
    if (bounds.shape!=(2,) or not np.isfinite(bounds).all() or bounds[0]>=bounds[1]
        or x.ndim!=1 or not x.size or not np.isfinite(x).all()
        or not np.isfinite(z_m) or z_m>=0
        or not isinstance(quadrature_order,(int,np.integer)) or not 16<=quadrature_order<=160):
        raise ValueError('Ordered finite window, finite x, z<0 and quadrature16..160 required')
    s=solver;n=len(s.orders)
    if s.nv!=s.na:raise ValueError('Flat incident-medium background requires void_index=incident_index')
    diff=s.orders[:,None]-s.orders[None,:]
    mask=np.zeros((n,n),complex)
    for a,b in s.segments:
        a=max(a,bounds[0]);b=min(b,bounds[1])
        if b<=a:continue
        fraction=(b-a)/s.period_m
        mask+=fraction*np.sinc(diff*fraction)*np.exp(2j*np.pi*diff*(a+b)/(2*s.period_m))
    nodes,weights=roots_legendre(quadrature_order)
    z=(nodes+1)*s.height_m/2;weights=weights*s.height_m/2
    down=s._a[:,None]*np.exp(-1j*s.k0*s._beta[:,None]*(s.height_m-z))
    up=s._b[:,None]*np.exp(-1j*s.k0*s._beta[:,None]*z)
    phase=np.exp(-1j*s.beta_air[:,None]*z)
    chi=s.nr**2-s.na**2
    e=np.zeros((3,n),complex)
    if s.polarization=='TE':
        py=chi*mask@(s._e_basis@(down+up))
        e[1]=-1j*s.k0**2/(s.beta_air+s.beta_substrate)*np.sum(py*phase*weights,axis=1)
    else:
        f=s._w@(down-up)
        dx=(s._w*s._beta)@(down+up)
        ez=s._epsilon_inverse@s._q@f
        px=(1-s.na**2/s.nr**2)*mask@dx
        pz=chi*mask@ez
        integral=np.sum((s.beta_air[:,None]*px+s.q_m[:,None]*pz)*phase*weights,axis=1)
        e[0]=-1j*s.beta_substrate/(s.na**2*s.beta_substrate+s.ng**2*s.beta_air)*integral
        e[2]=s.q_m/s.beta_substrate*e[0]
    e*=np.exp(1j*s.beta_substrate*z_m)
    return e@np.exp(-1j*s.q_m[:,None]*x)
