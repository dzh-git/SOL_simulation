"""Small-grid diagnostics, independent physical-origin modal projection.

Not a production solver: the bidirectional option intentionally propagates
upward modes towards increasing depth and can amplify their evanescent noise.
All quantities use exp(+iwt), exp(-ik.r), Cartesian total E/H.
"""
from dataclasses import dataclass
import numpy as np
from scipy.constants import c, mu_0


def _grid(shape, period):
    ny, nx = shape
    x = (np.arange(nx)+.5)*period/nx-period/2
    y = (np.arange(ny)+.5)*period/ny-period/2
    qx, qy = np.meshgrid(-2*np.pi*np.fft.fftfreq(nx, period/nx),
                         -2*np.pi*np.fft.fftfreq(ny, period/ny), indexing='xy')
    return x, y, qx, qy


def _fourier(field, period):
    x, y, qx, qy = _grid(field.shape[-2:], period)
    return np.fft.fft2(field, axes=(-2,-1))/np.prod(field.shape[-2:])*np.exp(1j*(qx*x[0]+qy*y[0]))


def _inverse(coefficients, period):
    x, y, qx, qy = _grid(coefficients.shape[-2:], period)
    return np.fft.ifft2(coefficients*np.exp(-1j*(qx*x[0]+qy*y[0])),axes=(-2,-1))*np.prod(coefficients.shape[-2:])


@dataclass
class ModalPlane:
    period: float
    qx: np.ndarray
    qy: np.ndarray
    beta: np.ndarray
    total_E: np.ndarray
    total_H: np.ndarray
    down_E: np.ndarray
    down_H: np.ndarray
    up_E: np.ndarray
    up_H: np.ndarray
    propagating: np.ndarray

    def index(self, order):
        target=2*np.pi*np.asarray(order)/self.period
        found=np.argwhere(np.isclose(self.qx,target[0],atol=1e-3,rtol=1e-12)&
                          np.isclose(self.qy,target[1],atol=1e-3,rtol=1e-12))
        if len(found)!=1: raise ValueError('Order not present on this sampled grid')
        return tuple(found[0])

    def fields(self, distance, include_upward=False, propagating_only=False):
        if not np.isfinite(distance) or distance<0: raise ValueError('Nonnegative finite depth required')
        if include_upward and np.max(-self.beta.imag*distance)>600:
            raise ValueError('Upward evanescent amplification exceeds diagnostic range')
        phase=np.exp(-1j*self.beta*distance)
        mask=self.propagating if propagating_only else np.ones_like(self.beta,dtype=bool)
        e=self.down_E*phase*mask;h=self.down_H*phase*mask
        if include_upward:
            e=e+self.up_E/phase*mask;h=h+self.up_H/phase*mask
        return _inverse(e,self.period),_inverse(h,self.period)

    def power(self):
        """Per-cell down/up *propagating* flux, distinct from spectral E2."""
        def flux(e,h,sign):
            sz=.5*np.real(e[0]*h[1].conj()-e[1]*h[0].conj())
            return float(sign*np.sum(sz[self.propagating])*self.period**2)
        down=flux(self.down_E,self.down_H,-1)
        up=flux(self.up_E,self.up_H,1)
        return {'downward_propagating_power_W':down,'upward_propagating_power_W':up,
                'upward_to_downward_power':up/down if down>0 else None,
                'scope':'Propagating modes; lossless medium for directional power interpretation'}


def modal_plane(E,H,period,wavelength,index):
    """Solve the 2x2 Maxwell tangential admittance independently at each order."""
    E,H=np.asarray(E,complex),np.asarray(H,complex)
    if E.shape!=H.shape or E.ndim!=3 or E.shape[0]!=3 or min(E.shape[1:])<2:
        raise ValueError('Fields must have shape(3,Ny,Nx), Ny,Nx>=2')
    if not np.isfinite(E).all() or not np.isfinite(H).all():raise ValueError('Finite fields required')
    if not np.isfinite(period) or period<=0 or wavelength<=0: raise ValueError('Positive SI geometry required')
    k=2*np.pi*complex(index)/wavelength
    if k.real<=0 or k.imag>0:raise ValueError('Passive positive index required')
    _,_,qx,qy=_grid(E.shape[-2:],period)
    beta=np.sqrt(k*k-qx*qx-qy*qy+0j);beta=np.where(beta.imag>0,-beta,beta)
    safe=np.abs(beta)>abs(k)*1e-8
    ib=np.zeros_like(beta);np.divide(1,beta,out=ib,where=safe)
    ef,hf=_fourier(E,period),_fourier(H,period)
    omega_mu=2*np.pi*c/wavelength*mu_0
    a=qx*qy*ib/omega_mu;b=(beta+qy*qy*ib)/omega_mu
    cc=-(beta+qx*qx*ib)/omega_mu;dd=-a
    det=a*dd-b*cc
    idet=np.zeros_like(det);np.divide(1,det,out=idet,where=safe)
    diff=np.array([dd*hf[0]-b*hf[1],-cc*hf[0]+a*hf[1]])*idet
    down=(ef[:2]+diff)/2;up=(ef[:2]-diff)/2
    def complete(tangent,sign):
        ex,ey=tangent*safe
        ez=-sign*(qx*ex+qy*ey)*ib
        e=np.array([ex,ey,ez])
        h=np.array([qy*ez-sign*beta*ey,sign*beta*ex-qx*ez,qx*ey-qy*ex])/omega_mu
        return e,h
    de,dh=complete(down,-1);ue,uh=complete(up,1)
    return ModalPlane(period,qx,qy,beta,ef,hf,de,dh,ue,uh,(qx*qx+qy*qy<k.real*k.real)&safe)


def direct_orders(field,period,orders):
    """Direct quadrature of selected orders at physical origin, independent of FFT."""
    field=np.asarray(field,complex)
    x,y,_,_=_grid(field.shape[-2:],period)
    return np.array([np.mean(field*np.exp(2j*np.pi*(mx*x[None,:]+my*y[:,None])/period),axis=(-2,-1))
                     for mx,my in orders])


def field_errors(predicted,reference,fixed_scale):
    a,b=np.asarray(predicted),np.asarray(reference)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Matching finite arrays required')
    if not np.isfinite(fixed_scale) or fixed_scale<=0:raise ValueError('Positive fixed scale required')
    delta=a-b;norm=float(np.linalg.norm(b));peak=float(np.max(abs(b)))
    return {'relative_L2':float(np.linalg.norm(delta)/norm) if norm else None,
            'global_peak_normalized_max':float(np.max(abs(delta))/peak) if peak else None,
            'fixed_scale_max':float(np.max(abs(delta))/fixed_scale),
            'component_fixed_max':[float(np.max(abs(v))/fixed_scale) for v in delta]}


def lowpass_samples(field,period,target_shape,lowpass=True):
    """Evaluate a dense Fourier series at new cell centers, optionally lowpass.

    Strictly remove target Nyquist boundary orders, whose real-space aliases
    are ambiguous. Intended for small diagnostic grids, not production arrays.
    """
    coeff=_fourier(np.asarray(field),period)
    _,_,qx,qy=_grid(field.shape[-2:],period)
    ny,nx=target_shape
    if min(ny,nx)<2 or max(*target_shape,*field.shape[-2:])>256:raise ValueError('Small grids2..256 required')
    if lowpass:coeff=coeff*((abs(qx)<np.pi*nx/period-1e-3)&(abs(qy)<np.pi*ny/period-1e-3))
    x,y,_,_=_grid(target_shape,period)
    return np.einsum('ayx,jy,ix->aji',coeff,
        np.exp(-1j*y[:,None]*qy[:,0][None,:]),np.exp(-1j*x[:,None]*qx[0][None,:]))
