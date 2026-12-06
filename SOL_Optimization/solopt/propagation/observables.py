"""Use-scoped outgoing modes, fixed-plane power images and cautious ranking.

Filtering here happens AFTER the structure has been solved. It is not a
truncation prescription for a Maxwell solver. Full-current/evanescent errors
are preserved upstream and do not gate these independently measured outputs.
"""
from dataclasses import dataclass
import numpy as np
from scipy.constants import c,mu_0
from .diagnostics import modal_plane
from ..objectives.power import downward_poynting,disk_powers


@dataclass
class DownwardOrders:
    qx: np.ndarray
    qy: np.ndarray
    E: np.ndarray
    H: np.ndarray
    beta: np.ndarray
    period_m: float
    wavelength_m: float
    index: float
    source_depth_m: float

    @classmethod
    def from_components(cls,qx,qy,E,H,period_m,wavelength_m,index,source_depth_m):
        """Separate downward tangential waves, retain lossless propagating modes."""
        qx,qy=np.asarray(qx,float),np.asarray(qy,float)
        e,h=np.asarray(E,complex),np.asarray(H,complex)
        n=complex(index)
        if (n.imag!=0 or n.real<=0 or not np.isfinite(n) or
            not all(np.isfinite(v) and v>0 for v in (period_m,wavelength_m)) or
            not np.isfinite(source_depth_m) or source_depth_m<0):
            raise ValueError('Positive lossless medium/period/wavelength and nonnegative source depth required')
        if qx.ndim!=1 or qy.shape!=qx.shape or e.shape!=(3,len(qx)) or h.shape!=e.shape:
            raise ValueError('Matching modal q arrays and(3,N) complex E/H required')
        if not all(np.isfinite(a).all() for a in (qx,qy,e,h)):
            raise ValueError('Finite modal data required')
        k=2*np.pi*n.real/wavelength_m
        keep=qx*qx+qy*qy<k*k*(1-1e-14)
        if not np.any(keep):raise ValueError('No propagating orders in supplied spectrum')
        qx,qy,e,h=qx[keep],qy[keep],e[:,keep],h[:,keep]
        if len(np.unique(np.stack([qx,qy],axis=1),axis=0))!=len(qx):
            raise ValueError('Duplicate modal wavevectors')
        b=np.sqrt(k*k-qx*qx-qy*qy)
        om=2*np.pi*c/wavelength_m*mu_0
        # Invert downward tangential admittance. Hx=a Ex+b Ey,
        # Hy=cc Ex-a Ey. The total-E/H split removes returning waves.
        a=qx*qy/b/om;bb=(b+qy*qy/b)/om;cc=-(b+qx*qx/b)/om
        det=-a*a-bb*cc
        diff=np.array([(-a*h[0]-bb*h[1])/det,(-cc*h[0]+a*h[1])/det])
        ex,ey=(e[:2]+diff)/2
        ez=(qx*ex+qy*ey)/b
        de=np.array([ex,ey,ez])
        dh=np.array([qy*ez+b*ey,-b*ex-qx*ez,qx*ey-qy*ex])/om
        return cls(qx,qy,de,dh,b,float(period_m),float(wavelength_m),n.real,float(source_depth_m))

    @classmethod
    def from_sampled(cls,E,H,period_m,wavelength_m,index,source_depth_m):
        m=modal_plane(E,H,period_m,wavelength_m,index)
        return cls.from_components(m.qx.ravel(),m.qy.ravel(),m.total_E.reshape(3,-1),
            m.total_H.reshape(3,-1),period_m,wavelength_m,index,source_depth_m)

    def fields_at(self,target_depth_m,x_m,y_m,method='auto',spectral_shape=None):
        d=float(target_depth_m)-self.source_depth_m
        if not np.isfinite(d) or d<0:raise ValueError('Target depth must not precede source depth')
        x,y=np.asarray(x_m,float),np.asarray(y_m,float)
        if any(a.ndim!=1 or not a.size or not np.isfinite(a).all() for a in (x,y)):
            raise ValueError('Finite nonempty1D observation axes required')
        if method not in ('auto','direct','czt'):raise ValueError('auto/direct/czt evaluator required')
        if method=='czt' or (method=='auto' and len(self.qx)>8192):
            from .spectral_grid import czt_order_fields
            return czt_order_fields(self,target_depth_m,x,y,spectral_shape)
        # This compact evaluator is for small modal sets; the production
        # dense-grid CZT remains in periodic.py.
        if len(self.qx)*min(len(x),len(y))*16>512e6 or len(x)*len(y)*96>512e6:
            raise ValueError('Use dense FFT/CZT for this observation memory budget')
        phase=np.exp(-1j*self.beta*d)
        bx=np.exp(-1j*self.qx[:,None]*x);by=np.exp(-1j*self.qy[:,None]*y)
        return tuple(np.einsum('am,my,mx->ayx',a*phase,by,bx,optimize=True) for a in (self.E,self.H))

    def power_W(self):
        """Orthogonal periodic orders, complete cell area and physical -Sz."""
        return float(np.sum(downward_poynting(self.E,self.H))*self.period_m**2)


def complex_field_error(E,H,Er,Hr,shared_phase=None):
    """One phase factor for all components/orders and BOTH fields; no rescaling."""
    values=[np.asarray(a,complex) for a in (E,H,Er,Hr)]
    if any(a.shape!=values[0].shape or not np.isfinite(a).all() for a in values):
        raise ValueError('Matching finite fields required')
    # Fixed vacuum impedance gives E/H comparable units without fitting.
    z0=mu_0*c
    a=np.concatenate([values[0].ravel(),(z0*values[1]).ravel()])
    b=np.concatenate([values[2].ravel(),(z0*values[3]).ravel()])
    norm=np.linalg.norm(b)
    if norm==0:raise ValueError('Nonzero reference field required')
    if shared_phase is None:
        overlap=np.vdot(a,b);phase=overlap/abs(overlap) if abs(overlap)>0 else 1.+0j
    else:
        phase=complex(shared_phase)
        if not np.isfinite(phase) or abs(abs(phase)-1)>1e-10:
            raise ValueError('Shared phase must be finite and unit magnitude')
    return {'raw_relative_L2':float(np.linalg.norm(a-b)/norm),
            'shared_phase_aligned_relative_L2':float(np.linalg.norm(phase*a-b)/norm),
            'shared_phase_real_imag':[float(phase.real),float(phase.imag)],
            'alignment':'One phase for all orders and fullE/H; no amplitude adjustment'}


def compare_outputs(E,H,Er,Hr,x_m,y_m,radii_m,incident_power_W,image_tolerance=.05):
    a,b=downward_poynting(E,H),downward_poynting(Er,Hr)
    if a.shape!=b.shape or np.linalg.norm(b)==0:raise ValueError('Nonzero matching reference power image required')
    pred=disk_powers(E,H,x_m,y_m,radii_m,incident_power_W)
    ref=disk_powers(Er,Hr,x_m,y_m,radii_m,incident_power_W)
    err=float(np.linalg.norm(a-b)/np.linalg.norm(b))
    absolute=(np.asarray(pred['eta'])-ref['eta']).tolist()
    return {'power_density_relative_L2':err,'image_engineering_tolerance':image_tolerance,
            'image_engineering_target_passed':bool(err<=image_tolerance),
            'eta_signed_errors':absolute,'eta_absolute_errors':np.abs(absolute).tolist(),
            'eta_absolute_errors_percentage_points':(100*np.abs(absolute)).tolist(),
            'prediction_disks':pred,'reference_disks':ref,
            'complex_fields':complex_field_error(E,H,Er,Hr)}


def rank_candidates(records):
    if not records or len({r['name'] for r in records})!=len(records):raise ValueError('Distinct candidates required')
    for r in records:
        if not np.isfinite(r['eta']):raise ValueError('Finite efficiency required')
        bound=r.get('error_bound')
        if bound is not None and (not np.isfinite(bound) or bound<0):raise ValueError('Nonnegative finite error bound required')
    rows=sorted(records,key=lambda r:r['eta'],reverse=True)
    pairs=[]
    for a,b in zip(rows,rows[1:]):
        aa,bb=a.get('error_bound'),b.get('error_bound');gap=a['eta']-b['eta']
        total=aa+bb if aa is not None and bb is not None else None
        pairs.append({'higher':a['name'],'lower':b['name'],'gap':gap,'sum_error_bounds':total,
                      'order_certified':bool(total is not None and gap>total)})
    return {'ordered_candidates':rows,'adjacent_comparisons':pairs,
            'note':'Unknown bounds or overlapping intervals do not certify ranking.'}
