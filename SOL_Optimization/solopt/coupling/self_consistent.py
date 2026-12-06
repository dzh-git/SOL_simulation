"""Bounded self-consistent strip polarization solver, independent of RCWA.

Fourier x / piecewise-constant z volume integral equation in the flat
incident-medium/substrate background. All inputs describe the structure;
no reference fields, fitted currents or RCWA eigenmodes enter this solver.
Time +iwt, transverse exp(-iqx), passive outgoing beta.imag<=0.
"""
import time
import numpy as np
from scipy.constants import c,mu_0,epsilon_0
from scipy.linalg import lu_factor,lu_solve
from scipy.sparse.linalg import LinearOperator,gmres
from ..geometry.coding import merged_rings


def outgoing_root(value):
    b=np.sqrt(np.asarray(value,dtype=complex))
    return np.where(b.imag>0,-b,b)


class SelfConsistentStrip:
    @property
    def current_density_coefficients(self):
        """Physical J [A/m²], component order y for TE and (x,z) for TM."""
        return 1j*(2*np.pi*c/self.wavelength_m)*epsilon_0*self.polarization_coefficients

    @classmethod
    def from_task(cls,task,polarization,*,harmonics=81,z_cells=64,relative_tolerance=1e-8):
        """Use only the saved structure/illumination inputs, never its fields."""
        cfg=task['config'];p=cfg['physics'];g=cfg['geometry'];settings=cfg['comsol']
        if task['kind'] not in ('planar','planar_periodic') or settings.get('strip_boundary')!='periodic_supercell' or task.get('uniform',False):
            raise ValueError('Explicit periodic strip task required; no radial/uniform override')
        dr=g['cell_width_nm']*1e-9
        width=max(len(task['pattern']),settings['supercell_cells'])*dr+2*settings['guard_nm']*1e-9
        return cls(period_m=width,wavelength_m=p['wavelength_nm']*1e-9,height_m=g['ring_height_nm']*1e-9,
            incident_index=p['incident_n'],substrate_index=complex(p['substrate_n'],-p['substrate_kappa']),
            relief_index=complex(p['ring_n'],-p['ring_kappa']),cell_width_m=dr,pattern=task['pattern'],
            polarization=polarization,harmonics=harmonics,z_cells=z_cells,amplitude=p['amplitude_V_per_m'],
            relative_tolerance=relative_tolerance)

    def __init__(self,*,period_m,wavelength_m,height_m,incident_index,
                 substrate_index,relief_index,cell_width_m,pattern,polarization,
                 harmonics=81,z_cells=64,amplitude=1.,relative_tolerance=1e-8):
        lengths=np.asarray([period_m,wavelength_m,height_m,cell_width_m],float)
        indices=np.asarray([incident_index,substrate_index,relief_index],complex)
        if (not np.isfinite(lengths).all() or np.any(lengths<=0)
            or not np.isfinite(indices).all() or np.any(indices.real<=0) or np.any(indices.imag!=0)):
            raise ValueError('Positive SI geometry and lossless positive scalar indices required')
        if (not isinstance(harmonics,(int,np.integer)) or harmonics<1 or harmonics>321 or harmonics%2!=1
            or not isinstance(z_cells,(int,np.integer)) or not 8<=z_cells<=128):
            raise ValueError('Odd total harmonics1..321 and z_cells8..128 required')
        if not pattern or set(pattern)-{'0','1'} or len(pattern)*cell_width_m>period_m*(1+1e-12):
            raise ValueError('Binary pattern must fit the centered period')
        if polarization not in ('TE','TM'):raise ValueError('TE or TM required')
        if not np.isfinite(amplitude) or abs(amplitude)==0 or not 1e-12<=relative_tolerance<=1e-4:
            raise ValueError('Finite nonzero amplitude and bounded relative tolerance required')
        self.period_m,self.wavelength_m,self.height_m,self.cell_width_m=lengths
        self.na,self.ng,self.nr=indices.real
        self.amplitude=complex(amplitude);self.polarization=polarization
        self.orders=np.arange(-(harmonics//2),harmonics//2+1)
        self.k0=2*np.pi/self.wavelength_m;self.q_m=2*np.pi*self.orders/self.period_m
        self.beta_air=outgoing_root((self.k0*self.na)**2-self.q_m**2)
        self.beta_substrate=outgoing_root((self.k0*self.ng)**2-self.q_m**2)
        if min(np.min(abs(self.beta_air)),np.min(abs(self.beta_substrate)))<self.k0*1e-9:
            raise ValueError('Exactly grazing retained order is unsupported')
        self.Z0=mu_0*c;self.z_cells=z_cells;self.dz=self.height_m/z_cells
        self.z_m=(np.arange(z_cells)+.5)*self.dz
        origin=-len(pattern)*cell_width_m/2
        self.segments=[(a+origin,b+origin) for a,b in merged_rings(pattern,cell_width_m)]
        diff=self.orders[:,None]-self.orders[None,:]
        self.mask=np.zeros((harmonics,harmonics),complex)
        for a,b in self.segments:
            fraction=(b-a)/self.period_m
            self.mask+=fraction*np.sinc(diff*fraction)*np.exp(2j*np.pi*diff*(a+b)/(2*self.period_m))
        self.chi=(self.nr**2-self.na**2)*self.mask
        self.inverse_epsilon=np.eye(harmonics)/self.na**2+(1/self.nr**2-1/self.na**2)*self.mask
        self.r0=(self.na-self.ng)/(self.na+self.ng)
        self.t0=2*self.na/(self.na+self.ng)
        background=self.amplitude*(np.exp(1j*self.k0*self.na*self.z_m)+self.r0*np.exp(-1j*self.k0*self.na*self.z_m))
        self.background=np.zeros((harmonics,z_cells),complex);self.background[harmonics//2]=background
        started=time.perf_counter()
        if polarization=='TE':self._solve_te(relative_tolerance)
        else:self._solve_tm(relative_tolerance)
        self.solve_info['seconds']=time.perf_counter()-started
        self._outgoing_amplitudes()

    def _scalar_kernels(self):
        b=self.beta_air[:,None,None];z=self.z_m
        self.cell_factor=2*np.sin(self.beta_air*self.dz/2)/self.beta_air
        direct=np.exp(-1j*b*abs(z[:,None]-z[None,:]))*self.cell_factor[:,None,None]
        diag=np.arange(self.z_cells)
        direct[:,diag,diag]=(2*(-np.expm1(-1j*self.beta_air*self.dz/2))/(1j*self.beta_air))[:,None]
        reflection=np.exp(-1j*b*(z[:,None]+z[None,:]))*self.cell_factor[:,None,None]
        return direct,reflection

    def _linear_solve(self,matvec,rhs,factors,tol):
        shape=rhs.shape;flat=rhs.ravel();history=[]
        def precondition(v):
            value=v.reshape(shape)
            return np.array([lu_solve(f,a,check_finite=False) for f,a in zip(factors,value)]).ravel()
        a=LinearOperator((flat.size,flat.size),matvec=lambda v:matvec(v.reshape(shape)).ravel(),dtype=complex)
        m=LinearOperator(a.shape,matvec=precondition,dtype=complex)
        solution,info=gmres(a,flat,M=m,rtol=tol,atol=0.,restart=60,maxiter=20,
                            callback=history.append,callback_type='pr_norm')
        residual=float(np.linalg.norm(a@solution-flat)/max(np.linalg.norm(flat),1e-300))
        self.solve_info={'converged':bool(info==0 and residual<=max(10*tol,1e-10)),
            'gmres_info':int(info),'relative_residual':residual,'iterations':len(history),
            'preconditioned_residual_history':[float(v) for v in history],
            'reference_fields_used':False,'unknowns':int(flat.size),
            'equation':'P=chi(E_background + G_layered P), self-consistent globally over all bits',
            'source':'Independent Python volume-integral equation, NOT COMSOL/RCWA reference',
            'production_authorized':False}
        if not self.solve_info['converged']:raise RuntimeError(f'GMRES failed: info={info}, relative residual={residual:g}')
        return solution.reshape(shape)

    def _solve_te(self,tol):
        direct,reflection=self._scalar_kernels()
        r=(self.beta_air-self.beta_substrate)/(self.beta_air+self.beta_substrate)
        self.green_te=-1j*self.k0**2/(2*self.beta_air[:,None,None])*(direct+r[:,None,None]*reflection)
        mean=self.chi[len(self.orders)//2,len(self.orders)//2]
        factors=[lu_factor(np.eye(self.z_cells)-mean*g,check_finite=False) for g in self.green_te]
        def response(p):return np.einsum('mij,mj->mi',self.green_te,p)
        current=self._linear_solve(lambda p:p-self.chi@response(p),self.chi@self.background,factors,tol)
        self.polarization_coefficients=current[None,:,:]
        self.internal_E_coefficients=np.zeros((3,*current.shape),complex)
        self.internal_E_coefficients[1]=self.background+response(current)

    def _solve_tm(self,tol):
        """Two coupled physical polarization components, including -Pz/eps_a.

        Normal-x: Px=R Dx=R(eps_a Ex+Px), R=I-eps_a[1/eps].
        Tangential-z: Pz=[eps-eps_a] Ez. This is Li-compatible Galerkin
        factorization, not the inaccurate truncated product [eps] Ex.
        """
        direct,reflection=self._scalar_kernels()
        ea,eg=self.na**2,self.ng**2
        b=self.beta_air[:,None,None];q=self.q_m[:,None,None]
        r=(ea*self.beta_substrate-eg*self.beta_air)/(ea*self.beta_substrate+eg*self.beta_air)
        reflected=r[:,None,None]*reflection
        sign=np.sign(self.z_m[:,None]-self.z_m[None,:])
        gxx=-1j*b/(2*ea)*(direct+reflected)
        gxz=1j*q/(2*ea)*(sign*direct-reflected)
        gzx=1j*q/(2*ea)*(sign*direct+reflected)
        gzz=-1j*q*q/(2*ea*b)*(direct-reflected)
        self.green_tm=(gxx,gxz,gzx,gzz)
        identity=np.eye(len(self.orders));R=identity-ea*self.inverse_epsilon;C=ea*identity+self.chi
        mid=len(self.orders)//2;nz=self.z_cells;iz=np.eye(nz)
        factors=[]
        for i in range(len(self.orders)):
            block=np.block([[ea*self.inverse_epsilon[mid,mid]*iz-ea*R[mid,mid]*gxx[i],-ea*R[mid,mid]*gxz[i]],
                            [-self.chi[mid,mid]*gzx[i],C[mid,mid]/ea*iz-self.chi[mid,mid]*gzz[i]]])
            factors.append(lu_factor(block,check_finite=False))
        def response(px,pz):
            return (np.einsum('mij,mj->mi',gxx,px)+np.einsum('mij,mj->mi',gxz,pz),
                    np.einsum('mij,mj->mi',gzx,px)+np.einsum('mij,mj->mi',gzz,pz))
        def matvec(value):
            px,pz=value[:,:nz],value[:,nz:];gx,gz=response(px,pz)
            return np.concatenate([ea*self.inverse_epsilon@px-ea*R@gx,C@pz/ea-self.chi@gz],axis=1)
        rhs=np.concatenate([ea*R@self.background,np.zeros_like(self.background)],axis=1)
        value=self._linear_solve(matvec,rhs,factors,tol)
        px,pz=value[:,:nz],value[:,nz:]
        self.polarization_coefficients=np.array([px,pz])
        gx,gz=response(px,pz)
        self.internal_E_coefficients=np.array([self.background+gx,np.zeros_like(gx),gz-pz/ea])

    def _outgoing_amplitudes(self):
        b=self.beta_air[:,None];z=self.z_m
        w_down=self.cell_factor[:,None]*np.exp(-1j*b*z)
        w_up=self.cell_factor[:,None]*np.exp(-1j*b*(self.height_m-z))
        w_ref=self.cell_factor[:,None]*np.exp(-1j*b*(self.height_m+z))
        if self.polarization=='TE':
            p=self.polarization_coefficients[0]
            r=(self.beta_air-self.beta_substrate)/(self.beta_air+self.beta_substrate)
            self.transmitted=-1j*self.k0**2/(self.beta_air+self.beta_substrate)*np.sum(w_down*p,axis=1)
            self.reflected=-1j*self.k0**2/(2*self.beta_air)*np.sum((w_up+r[:,None]*w_ref)*p,axis=1)
            ya=self.beta_air/self.k0;yg=self.beta_substrate/self.k0
        else:
            px,pz=self.polarization_coefficients;ea,eg=self.na**2,self.ng**2;q=self.q_m[:,None]
            r=(ea*self.beta_substrate-eg*self.beta_air)/(ea*self.beta_substrate+eg*self.beta_air)
            down_source=self.beta_air[:,None]*px+q*pz
            up_source=self.beta_air[:,None]*px-q*pz
            self.transmitted=-1j*self.beta_substrate/(ea*self.beta_substrate+eg*self.beta_air)*np.sum(w_down*down_source,axis=1)
            self.reflected=-1j/(2*ea)*np.sum(w_up*up_source+r[:,None]*w_ref*down_source,axis=1)
            ya=ea*self.k0/self.beta_air;yg=eg*self.k0/self.beta_substrate
        zero=len(self.orders)//2
        self.transmitted[zero]+=self.t0*self.amplitude
        self.reflected[zero]+=self.r0*self.amplitude*np.exp(-1j*self.k0*self.na*self.height_m)
        self.reflected_power_by_order=ya.real*abs(self.reflected)**2/(self.na*abs(self.amplitude)**2)
        self.transmitted_power_by_order=yg.real*abs(self.transmitted)**2/(self.na*abs(self.amplitude)**2)
        r,t=float(self.reflected_power_by_order.sum()),float(self.transmitted_power_by_order.sum())
        self.power={'R':r,'T':t,'closed_balance':r+t-1,'side_flux':0.,'absorption':0.,
            'incident_W_per_m':self.na*abs(self.amplitude)**2*self.period_m/(2*self.Z0),
            'side_flux_source':'Exact cancellation of paired periodic sides; not an independent quadrature audit',
            'absorption_source':'Exact analytic zero for configured lossless materials'}

    def order_fields(self,z_m):
        z=float(z_m);n=len(self.orders)
        if not np.isfinite(z) or 0<z<self.height_m:
            raise ValueError('Observation must be in uniform air z>=height or substrate z<=0')
        e=np.zeros((3,n),complex);h=np.zeros_like(e)
        if z<=0:
            down=self.transmitted*np.exp(1j*self.beta_substrate*z);up=np.zeros(n,complex)
            beta=self.beta_substrate
        else:
            down=np.zeros(n,complex);down[n//2]=self.amplitude*np.exp(1j*self.k0*self.na*z)
            up=self.reflected*np.exp(-1j*self.beta_air*(z-self.height_m));beta=self.beta_air
        if self.polarization=='TE':
            e[1]=down+up;h[0]=beta/self.k0/self.Z0*(down-up);h[2]=self.q_m/self.k0/self.Z0*(down+up)
        else:
            eps=self.ng**2 if z<=0 else self.na**2
            e[0]=down+up;e[2]=self.q_m/beta*(down-up)
            h[1]=-eps*self.k0/beta/self.Z0*(down-up)
        return {'orders':self.orders.copy(),'E':e,'H':h,'q_m':self.q_m.copy()}

    def fields(self,x_m,z_m):
        x=np.asarray(x_m,float)
        if x.ndim!=1 or not x.size or not np.isfinite(x).all():raise ValueError('Finite nonempty x array required')
        order=self.order_fields(z_m);basis=np.exp(-1j*self.q_m[:,None]*x)
        return order['E']@basis,order['H']@basis
