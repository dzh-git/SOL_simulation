"""Read-only modal consistency diagnostics; never a source-acceptance gate."""
import numpy as np


def tm_electric_split(mode):
    """Separate nonzero TM using E_parallel and physical Ez on one plane.

    q is the wavevector of exp(-i q.r). Downward Ez=|q|/beta E_parallel;
    upward Ez=-|q|/beta E_parallel. A single E plane cannot separate TE or
    zero-order directions. Those entries, and singular grazing entries,
    are excluded, never silently substituted for a full E/H audit.
    """
    q=np.hypot(mode.qx,mode.qy)
    eligible=(q>0)&(abs(mode.beta)>1e-8*abs(mode.beta[0,0]))
    qhat=np.zeros((2,*q.shape))
    np.divide(np.array([mode.qx,mode.qy]),q,out=qhat,where=q>0)
    parallel=np.sum(qhat*mode.total_E[:2],axis=0)
    correction=np.zeros_like(parallel)
    np.divide(mode.beta*mode.total_E[2],q,out=correction,where=eligible)
    result={'eligible':eligible}
    for direction,sign in [('down',1),('up',-1)]:
        tangent=.5*(parallel+sign*correction)*eligible
        e=np.zeros_like(mode.total_E)
        e[:2]=qhat*tangent
        np.divide(sign*q*tangent,mode.beta,out=e[2],where=eligible)
        result[direction+'_E']=e
    return result


def stable_plane_prediction(coefficients, beta, z_m, direction):
    """Test a one-way homogeneous mode from the non-amplifying end plane.

    coefficients has shape (planes, ..., modes); beta must broadcast to
    each plane. z_m is the laboratory coordinate, not positive depth.
    Reports raw residuals; no fitted amplitude or phase, no acceptance.
    """
    a=np.asarray(coefficients,complex);beta=np.asarray(beta,complex)
    z=np.asarray(z_m,float)
    if (direction not in ('down','up') or a.ndim<2 or z.ndim!=1 or
        len(z)<2 or len(set(z))!=len(z) or a.shape[0]!=len(z) or
        not np.isfinite(a).all() or not np.isfinite(beta).all() or
        not np.isfinite(z).all() or np.any(beta.imag>0)):
        raise ValueError('Distinct finite planes, passive beta and down/up direction required')
    if np.broadcast_shapes(beta.shape,a.shape[1:])!=a.shape[1:]:
        raise ValueError('beta must broadcast to a single coefficient plane')
    source=int(np.argmax(z) if direction=='down' else np.argmin(z))
    dz=(z-z[source]).reshape((len(z),)+(1,)*(a.ndim-1))
    phase=np.exp((1 if direction=='down' else -1)*1j*beta*dz)
    predicted=a[source]*phase
    return {'source_index':source,'predicted':predicted,'residual':a-predicted}
