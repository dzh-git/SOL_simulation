"""Small3D globally coupled layered-background volume-integral prototype.

Lateral FFT collocation and piecewise-constant axial currents. No RCWA/FEM
fields enter predictions. This uncompressed prototype is explicitly bounded
to small cells; it is not a laptop160um solver. Interface discontinuities
need independent output convergence tests (no Li factorization is claimed).
"""
import time
import numpy as np
from scipy.constants import c,mu_0
from scipy.sparse.linalg import LinearOperator,gmres
from .self_consistent import outgoing_root
from ..propagation.observables import DownwardOrders


def require_lossless_physics(physics):
    """Prevent general configuration interfaces from silently dropping loss."""
    if any(physics.get(key,0.)!=0 for key in ('substrate_kappa','ring_kappa')):
        raise ValueError('This bounded GridVIE prototype is lossless only; nonzero kappa is unsupported')


class GridVIE:
    def __init__(self,*,period_m,wavelength_m,height_m,incident_index,substrate_index,
                 relief_index,material_fraction,z_cells=16,amplitude=1.,polarization_axis='x',
                 relative_tolerance=1e-6,max_iterations=300):
        lengths=np.array([period_m,wavelength_m,height_m],float)
        indices=np.array([incident_index,substrate_index,relief_index],complex)
        fraction=np.asarray(material_fraction,float)
        if (not np.isfinite(lengths).all() or np.any(lengths<=0) or
            not np.isfinite(indices).all() or np.any(indices.real<=0) or np.any(indices.imag!=0)):
            raise ValueError('Positive SI geometry and lossless scalar materials required')
        if (fraction.ndim!=2 or fraction.shape[0]!=fraction.shape[1] or not 4<=len(fraction)<=96 or
            not np.isfinite(fraction).all() or np.any((fraction<0)|(fraction>1))):
            raise ValueError('Small square4..96 material-fraction grid in[0,1] required')
        if type(z_cells)!=int or not 4<=z_cells<=64 or polarization_axis not in ('x','y'):
            raise ValueError('z_cells4..64 and Cartesianx/y polarization required')
        if not 1e-10<=relative_tolerance<=1e-3 or not np.isfinite(amplitude) or amplitude==0:
            raise ValueError('Bounded tolerance and finite nonzero amplitude required')
        if 5*fraction.size*z_cells*z_cells*16+3*fraction.size*z_cells*16*32>1.4e9:
            raise MemoryError('Uncompressed axial kernels exceed small-model budget')
        self.period_m,self.wavelength_m,self.height_m=lengths
        self.na,self.ng,self.nr=indices.real;self.amplitude=complex(amplitude)
        self.n=len(fraction);self.nz=z_cells;self.dz=height_m/z_cells
        self.z=(np.arange(z_cells)+.5)*self.dz;self.k0=2*np.pi/wavelength_m;self.Z0=mu_0*c
        self.qx,self.qy=np.meshgrid(-2*np.pi*np.fft.fftfreq(self.n,period_m/self.n),
                                  -2*np.pi*np.fft.fftfreq(self.n,period_m/self.n),indexing='xy')
        self.q=np.hypot(self.qx,self.qy)
        self.ux=np.ones_like(self.q);self.uy=np.zeros_like(self.q)
        np.divide(self.qx,self.q,out=self.ux,where=self.q!=0);np.divide(self.qy,self.q,out=self.uy,where=self.q!=0)
        self.ba=outgoing_root((self.k0*self.na)**2-self.q**2)
        self.bg=outgoing_root((self.k0*self.ng)**2-self.q**2)
        if min(abs(self.ba).min(),abs(self.bg).min())<self.k0*1e-8:raise ValueError('Exactly grazing retained order unsupported')
        self.fraction=fraction;self.chi=(self.nr**2-self.na**2)*fraction
        self.polarization_axis=polarization_axis
        self.r0=(self.na-self.ng)/(self.na+self.ng);self.t0=2*self.na/(self.na+self.ng)
        self._kernels()
        started=time.perf_counter();self._solve(relative_tolerance,max_iterations)
        self.solve_info['seconds']=time.perf_counter()-started
        self._outgoing()

    def _kernels(self):
        b=self.ba.reshape(-1,1,1);z=self.z
        # Avoid sin(i*large)*exp(-large) overflow by combining exponents.
        upper=z[:,None];lower=z[None,:];distance=abs(upper-lower)
        a=distance-self.dz/2;bb=distance+self.dz/2
        direct=(np.exp(-1j*b*np.maximum(a,0))-np.exp(-1j*b*bb))/(1j*b)
        diag=np.arange(self.nz)
        direct[:,diag,diag]=2*(-np.expm1(-1j*self.ba.ravel()*self.dz/2)/(1j*self.ba.ravel()))[:,None]
        reflection=(np.exp(-1j*b*(upper+lower-self.dz/2))-np.exp(-1j*b*(upper+lower+self.dz/2)))/(1j*b)
        ea,eg=self.na**2,self.ng**2;bg=self.bg.reshape(-1,1,1);q=self.q.reshape(-1,1,1)
        rs=(b-bg)/(b+bg);rp=(ea*bg-eg*b)/(ea*bg+eg*b)
        rr=rp*reflection;sign=np.sign(upper-lower)
        self.gte=-1j*self.k0**2/(2*b)*(direct+rs*reflection)
        self.gpp=-1j*b/(2*ea)*(direct+rr)
        self.gpz=1j*q/(2*ea)*(sign*direct-rr)
        self.gzp=1j*q/(2*ea)*(sign*direct+rr)
        self.gzz=-1j*q*q/(2*ea*b)*(direct-rr)

    def _response(self,p):
        # Array components, z, y, x; raw FFT coefficients reference the first
        # cell center. Green convolution is translation invariant laterally.
        pf=np.fft.fft2(p,axes=(-2,-1))
        pp=(self.ux*pf[0]+self.uy*pf[1]).reshape(self.nz,-1).T
        ps=(-self.uy*pf[0]+self.ux*pf[1]).reshape(self.nz,-1).T
        pz=pf[2].reshape(self.nz,-1).T
        multiply=lambda g,v:np.einsum('mij,mj->mi',g,v,optimize=True)
        ep=(multiply(self.gpp,pp)+multiply(self.gpz,pz)).T.reshape(self.nz,self.n,self.n)
        es=multiply(self.gte,ps).T.reshape(self.nz,self.n,self.n)
        ez=(multiply(self.gzp,pp)+multiply(self.gzz,pz)).T.reshape(self.nz,self.n,self.n)
        out=np.array([self.ux*ep-self.uy*es,self.uy*ep+self.ux*es,ez])
        result=np.fft.ifft2(out,axes=(-2,-1))
        result[2]-=p[2]/self.na**2
        return result

    def _solve(self,tol,max_iterations):
        bg=self.amplitude*(np.exp(1j*self.k0*self.na*self.z)+self.r0*np.exp(-1j*self.k0*self.na*self.z))
        shape=(3,self.nz,self.n,self.n);rhs=np.zeros(shape,complex)
        rhs[0 if self.polarization_axis=='x' else 1]=self.chi*bg[:,None,None]
        flat=rhs.ravel();history=[]
        def action(v):
            p=v.reshape(shape)
            return (p-self.chi*self._response(p)).ravel()
        op=LinearOperator((flat.size,flat.size),matvec=action,dtype=complex)
        diagonal=np.broadcast_to(1+self.chi/(3*self.na**2),shape).ravel()
        pre=LinearOperator(op.shape,matvec=lambda v:v/diagonal,dtype=complex)
        if np.linalg.norm(flat)==0:solution=np.zeros_like(flat);info=0
        else:solution,info=gmres(op,flat,M=pre,rtol=tol,atol=0,restart=30,
            maxiter=max(1,int(np.ceil(max_iterations/30))),callback=history.append,callback_type='pr_norm')
        residual=float(np.linalg.norm(action(solution)-flat)/max(np.linalg.norm(flat),1e-300))
        self.solve_info={'converged':bool(info==0 and residual<10*tol),'relative_residual':residual,
            'iterations':len(history),'gmres_info':int(info),'residual_history':[float(v) for v in history],
            'reference_fields_used':False,'unknowns':int(flat.size),'source':'Independent3D FFT-layered-VIE prototype',
            'discretization':'Lateral collocation, axial piecewise constant; no Li factorization claimed',
            'structure_model_validated':False,'production_authorized':False}
        if not self.solve_info['converged']:raise RuntimeError(f'GridVIE GMRES did not converge: {info},residual={residual:g}')
        self.P=solution.reshape(shape)

    def _outgoing(self):
        # Integrated currents in TE/TM basis at interface / top reference.
        pf=np.fft.fft2(self.P,axes=(-2,-1))/(self.n*self.n)
        pp=self.ux*pf[0]+self.uy*pf[1];ps=-self.uy*pf[0]+self.ux*pf[1];pz=pf[2]
        b=self.ba;bg=self.bg;ea,eg=self.na**2,self.ng**2;z=self.z[:,None,None]
        def integral(distance):
            return (np.exp(-1j*b*(distance-self.dz/2))-np.exp(-1j*b*(distance+self.dz/2)))/(1j*b)
        wd=integral(z);wu=integral(self.height_m-z);wr=integral(self.height_m+z)
        ts=-1j*self.k0**2/(b+bg)*np.sum(wd*ps,axis=0)
        tp=-1j*bg/(ea*bg+eg*b)*np.sum(wd*(b*pp+self.q*pz),axis=0)
        rs=(b-bg)/(b+bg);rp=(ea*bg-eg*b)/(ea*bg+eg*b)
        us=-1j*self.k0**2/(2*b)*np.sum((wu+rs*wr)*ps,axis=0)
        up=-1j/(2*ea)*np.sum(wu*(b*pp-self.q*pz)+rp*wr*(b*pp+self.q*pz),axis=0)
        tx=self.ux*tp-self.uy*ts;ty=self.uy*tp+self.ux*ts
        rx=self.ux*up-self.uy*us;ry=self.uy*up+self.ux*us
        index=0 if self.polarization_axis=='x' else 1
        (tx if index==0 else ty)[0,0]+=self.t0*self.amplitude
        (rx if index==0 else ry)[0,0]+=self.r0*self.amplitude*np.exp(-1j*self.k0*self.na*self.height_m)
        # Convert first-center FFT coefficients to the laboratory origin.
        x0=-self.period_m/2+self.period_m/(2*self.n)
        origin=np.exp(1j*(self.qx+self.qy)*x0)
        self.tx,self.ty,self.rx,self.ry=[v*origin for v in (tx,ty,rx,ry)]
        pin=self.na*abs(self.amplitude)**2*self.period_m**2/(2*self.Z0)
        transmitted=self.outgoing_substrate(0.).power_W()/pin
        e,h=self._complete(self.rx,self.ry,self.ba,+1)
        mask=self.q**2<(self.k0*self.na)**2
        sz=.5*np.real(e[0]*h[1].conj()-e[1]*h[0].conj())
        reflected=float(sz[mask].sum()*self.period_m**2/pin)
        self.power={'R':reflected,'T':transmitted,'closed_balance':reflected+transmitted-1,
            'incident_power_W':pin,'side_flux':0.,'side_flux_source':'Exact periodic pair cancellation',
            'absorption':0.,'absorption_source':'Configured lossless materials, analytic zero'}

    def _complete(self,ex,ey,beta,direction):
        ez=-direction*(self.qx*ex+self.qy*ey)/beta
        e=np.array([ex,ey,ez]);om=self.k0*self.Z0
        h=np.array([self.qy*ez-direction*beta*ey,direction*beta*ex-self.qx*ez,self.qx*ey-self.qy*ex])/om
        return e,h

    def outgoing_substrate(self,depth_m):
        if not np.isfinite(depth_m) or depth_m<0:raise ValueError('Nonnegative outgoing depth required')
        e,h=self._complete(self.tx,self.ty,self.bg,-1)
        phase=np.exp(-1j*self.bg*depth_m)
        return DownwardOrders.from_components(self.qx.ravel(),self.qy.ravel(),
            (e*phase).reshape(3,-1),(h*phase).reshape(3,-1),self.period_m,self.wavelength_m,self.ng,depth_m)
