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
from .axial_green import AxialRecurrence
from .current_space import CurrentSpace
from .projected_green import ProjectedResponse
from .grid_memory import memory_layout


def require_lossless_physics(physics):
    """Prevent general configuration interfaces from silently dropping loss."""
    if any(physics.get(key,0.)!=0 for key in ('substrate_kappa','ring_kappa')):
        raise ValueError('This bounded GridVIE prototype is lossless only; nonzero kappa is unsupported')


class GridVIE:
    def __init__(self,*,period_m,wavelength_m,height_m,incident_index,substrate_index,
                 relief_index,material_fraction,z_cells=16,amplitude=1.,polarization_axis='x',
                 relative_tolerance=1e-6,max_iterations=300,axial_kernel='recursive',
                 material_only=False,mirror=False,basis_size=None,gmres_restart=30,nyquist_policy='legacy',preconditioner='diagonal',axial_basis=None,
                 execution='expanded',frequency_block=2048,initial_coefficients=None):
        lengths=np.array([period_m,wavelength_m,height_m],float)
        indices=np.array([incident_index,substrate_index,relief_index],complex)
        fraction=np.asarray(material_fraction,float)
        if (not np.isfinite(lengths).all() or np.any(lengths<=0) or
            not np.isfinite(indices).all() or np.any(indices.real<=0) or np.any(indices.imag!=0)):
            raise ValueError('Positive SI geometry and lossless scalar materials required')
        if (fraction.ndim!=2 or fraction.shape[0]!=fraction.shape[1] or not 4<=len(fraction)<=256 or
            not np.isfinite(fraction).all() or np.any((fraction<0)|(fraction>1))):
            raise ValueError('Bounded square4..256 material-fraction grid in[0,1] required')
        if type(z_cells)!=int or not 4<=z_cells<=64 or polarization_axis not in ('x','y'):
            raise ValueError('z_cells4..64 and Cartesianx/y polarization required')
        if not 1e-10<=relative_tolerance<=1e-3 or not np.isfinite(amplitude) or amplitude==0:
            raise ValueError('Bounded tolerance and finite nonzero amplitude required')
        if axial_kernel not in ('dense','recursive'):raise ValueError('dense or recursive axial kernel required')
        if execution not in ('expanded','projected'):raise ValueError('expanded or projected execution required')
        if execution=='projected' and axial_kernel!='recursive':raise ValueError('Projected execution uses its own projected kernels, not dense reference')
        self.execution=execution;self.frequency_block=frequency_block
        kernel_bytes=5*fraction.size*z_cells*z_cells*16 if axial_kernel=='dense' else 3*fraction.size*16
        if type(gmres_restart)!=int or not 4<=gmres_restart<=60:raise ValueError('GMRES restart4..60 required')
        space=CurrentSpace(fraction,z_cells,material_only=material_only,mirror=mirror,
            polarization_axis=polarization_axis,basis_size=basis_size,axial_basis=axial_basis)
        self.initial_coefficients=None
        if initial_coefficients is not None:
            value=np.asarray(initial_coefficients,complex)
            if execution!='projected' or value.shape!=(space.size,)or not np.isfinite(value).all():
                raise ValueError('Valid projected initial coefficients required')
            self.initial_coefficients=value.copy()
        if execution=='projected':
            self.memory_preflight=memory_layout(len(fraction),z_cells,space.rank,gmres_restart,space.points,execution,frequency_block)
            estimate=self.memory_preflight['total_estimate_bytes']+(0 if self.initial_coefficients is None else self.initial_coefficients.nbytes)
        else:estimate=kernel_bytes+space.size*16*(gmres_restart+4)+9*3*fraction.size*z_cells*16
        if estimate>4.4e9:raise MemoryError('Kernel/Krylov/full-grid workspace estimate exceeds bounded local budget')
        self.estimated_workspace_bytes=estimate
        self.axial_kernel=axial_kernel;self.response_calls=0;self.response_seconds=0.
        if nyquist_policy not in ('legacy','symmetric'):raise ValueError('legacy or symmetric Nyquist policy required')
        if mirror and nyquist_policy!='symmetric':raise ValueError('Mirror compression requires explicit symmetric Nyquist policy')
        self.nyquist_policy=nyquist_policy
        if preconditioner not in ('diagonal','column'):raise ValueError('diagonal or column preconditioner required')
        self.preconditioner_kind=preconditioner;self.preconditioner_build_seconds=0.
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
        self.gmres_restart=gmres_restart
        self.space=space
        self.r0=(self.na-self.ng)/(self.na+self.ng);self.t0=2*self.na/(self.na+self.ng)
        self.nyquist_mask=np.zeros_like(self.q,dtype=bool)
        if nyquist_policy=='symmetric' and self.n%2==0 and execution=='expanded':
            self.nyquist_mask[self.n//2,:]=True;self.nyquist_mask[:,self.n//2]=True
            self.nyquist_axial=AxialRecurrence(self.ba[self.nyquist_mask],self.nz,self.dz)
        started=time.perf_counter();self._kernels();self.kernel_build_seconds=time.perf_counter()-started
        started=time.perf_counter();self._solve(relative_tolerance,max_iterations)
        self.solve_info['seconds']=time.perf_counter()-started
        started=time.perf_counter();self._outgoing()
        self.solve_info.update(radiation_seconds=time.perf_counter()-started,kernel_build_seconds=self.kernel_build_seconds,execution=execution)

    def _kernels(self):
        if self.execution=='projected':
            self.projected=ProjectedResponse(self,self.frequency_block)
            return
        if self.axial_kernel=='recursive':
            self.axial=AxialRecurrence(self.ba.ravel(),self.nz,self.dz)
            return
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
        started=time.perf_counter();result=self._response_core(p)
        self.response_calls+=1;self.response_seconds+=time.perf_counter()-started
        return result

    def _response_core(self,p):
        # Array components, z, y, x; raw FFT coefficients reference the first
        # cell center. Green convolution is translation invariant laterally.
        pf=np.fft.fft2(p,axes=(-2,-1))
        pp=(self.ux*pf[0]+self.uy*pf[1]).reshape(self.nz,-1).T
        ps=(-self.uy*pf[0]+self.ux*pf[1]).reshape(self.nz,-1).T
        pz=pf[2].reshape(self.nz,-1).T
        if self.axial_kernel=='recursive':
            dd,ss,rr=self.axial.apply(np.array([pp,ps,pz]))
            b=self.ba.reshape(-1,1);bg=self.bg.reshape(-1,1);q=self.q.reshape(-1,1)
            ea,eg=self.na**2,self.ng**2;rs=(b-bg)/(b+bg);rp=(ea*bg-eg*b)/(ea*bg+eg*b)
            ep=(-1j*b/(2*ea)*(dd[0]+rp*rr[0])+1j*q/(2*ea)*(ss[2]-rp*rr[2])).T.reshape(self.nz,self.n,self.n)
            es=(-1j*self.k0**2/(2*b)*(dd[1]+rs*rr[1])).T.reshape(self.nz,self.n,self.n)
            ez=(1j*q/(2*ea)*(ss[0]+rp*rr[0])-1j*q*q/(2*ea*b)*(dd[2]-rp*rr[2])).T.reshape(self.nz,self.n,self.n)
        else:
            multiply=lambda g,v:np.einsum('mij,mj->mi',g,v,optimize=True)
            ep=(multiply(self.gpp,pp)+multiply(self.gpz,pz)).T.reshape(self.nz,self.n,self.n)
            es=multiply(self.gte,ps).T.reshape(self.nz,self.n,self.n)
            ez=(multiply(self.gzp,pp)+multiply(self.gzz,pz)).T.reshape(self.nz,self.n,self.n)
        out=np.array([self.ux*ep-self.uy*es,self.uy*ep+self.ux*es,ez])
        if np.any(self.nyquist_mask):
            # An even collocation grid has only one Nyquist sign. Odd cross
            # derivatives on that line must vanish to commute with physical
            # reflection. Keep the diagonal/even terms; this is an explicit
            # discretization option, never silently applied to old snapshots.
            m=self.nyquist_mask;v=pf[:,:,m].transpose(0,2,1)
            dd,ss,rr=self.nyquist_axial.apply(v)
            b=self.ba[m,None];bg=self.bg[m,None];q=self.q[m,None];ea,eg=self.na**2,self.ng**2
            rs=(b-bg)/(b+bg);rp=(ea*bg-eg*b)/(ea*bg+eg*b)
            gt=-1j*self.k0**2/(2*b)*(dd+rs*rr);gp=-1j*b/(2*ea)*(dd+rp*rr)
            pz=1j*q/(2*ea)*(ss[2]-rp*rr[2]);zp=1j*q/(2*ea)*(ss+rp*rr)
            zz=-1j*q*q/(2*ea*b)*(dd[2]-rp*rr[2])
            ux=self.ux[m,None];uy=self.uy[m,None]
            ix=np.indices(m.shape)[1][m];iy=np.indices(m.shape)[0][m]
            ax=(ix!=self.n//2)[:,None];ay=(iy!=self.n//2)[:,None];xy=ax*ay
            ex=ux*ux*gp[0]+uy*uy*gt[0]+xy*ux*uy*(gp[1]-gt[1])+ax*ux*pz
            ey=uy*uy*gp[1]+ux*ux*gt[1]+xy*ux*uy*(gp[0]-gt[0])+ay*uy*pz
            ez=ax*ux*zp[0]+ay*uy*zp[1]+zz
            out[:,:,m]=np.array([ex,ey,ez]).transpose(0,2,1)
        result=np.fft.ifft2(out,axes=(-2,-1))
        result[2]-=p[2]/self.na**2
        return result

    def _solve(self,tol,max_iterations):
        if self.execution=='projected':return self._solve_projected(tol,max_iterations)
        bg=self.amplitude*(np.exp(1j*self.k0*self.na*self.z)+self.r0*np.exp(-1j*self.k0*self.na*self.z))
        shape=(3,self.nz,self.n,self.n);rhs=np.zeros(shape,complex)
        rhs[0 if self.polarization_axis=='x' else 1]=self.chi*bg[:,None,None]
        flat=self.space.restrict(rhs);history=[]
        def action(v):
            p=self.space.expand(v)
            return self.space.restrict(p-self.chi*self._response(p))
        op=LinearOperator((flat.size,flat.size),matvec=action,dtype=complex)
        diagonal=self.space.diagonal(self.chi,self.na**2)
        if self.preconditioner_kind=='column':pre_action=self._column_preconditioner()
        else:pre_action=lambda v:v/diagonal
        pre=LinearOperator(op.shape,matvec=pre_action,dtype=complex)
        if np.linalg.norm(flat)==0:solution=np.zeros_like(flat);info=0
        else:solution,info=gmres(op,flat,M=pre,rtol=tol,atol=0,restart=self.gmres_restart,
            maxiter=max(1,int(np.ceil(max_iterations/self.gmres_restart))),callback=history.append,callback_type='pr_norm')
        residual=float(np.linalg.norm(action(solution)-flat)/max(np.linalg.norm(flat),1e-300))
        physical=self.space.expand(solution)
        full_residual=float(np.linalg.norm(physical-self.chi*self._response(physical)-rhs)/max(np.linalg.norm(rhs),1e-300))
        self.solve_info={'converged':bool(info==0 and residual<10*tol),'relative_residual':residual,
            'iterations':len(history),'gmres_info':int(info),'residual_history':[float(v) for v in history],
            'reference_fields_used':False,'unknowns':int(flat.size),'source':'Independent3D FFT-layered-VIE prototype',
            'discretization':'Lateral collocation, axial piecewise constant; no Li factorization claimed',
            'structure_model_validated':False,'production_authorized':False}
        self.solve_info.update(axial_kernel=self.axial_kernel,response_calls=self.response_calls,
            response_seconds=self.response_seconds,mean_response_seconds=self.response_seconds/max(self.response_calls,1),
            axial_kernel_storage_bytes=(self.axial.storage_bytes if self.axial_kernel=='recursive' else
                sum(v.nbytes for v in (self.gte,self.gpp,self.gpz,self.gzp,self.gzz))))
        self.solve_info.update(full_equation_relative_residual=full_residual,full_grid_unknowns=int(rhs.size),
            material_only=self.space.material_only,mirror=self.space.mirror,axial_basis_size=self.space.rank,
            gmres_restart=self.gmres_restart,unknown_vector_bytes=int(flat.nbytes),nyquist_policy=self.nyquist_policy)
        self.solve_info.update(preconditioner=self.preconditioner_kind,preconditioner_build_seconds=self.preconditioner_build_seconds,
            estimated_workspace_bytes=self.estimated_workspace_bytes)
        if not self.solve_info['converged']:raise RuntimeError(f'GridVIE GMRES did not converge: {info},residual={residual:g}')
        self.P=physical

    def _column_preconditioner(self):
        """Local axial-column block Jacobi, not a claimed circulant inverse.

        The diagonal spatial block is the mean Fourier Green symbol. Project
        its xx/yy and zz blocks onto the chosen axial basis and invert each
        distinct material fraction. Only r² blocks per fraction are retained.
        """
        if self.execution=='projected':return self._projected_column_preconditioner()
        started=time.perf_counter();basis=self.space.basis;r=self.space.rank
        ax=AxialRecurrence(self.ba.ravel(),self.nz,self.dz)
        b=self.ba.reshape(-1,1);bg=self.bg.reshape(-1,1);q=self.q.reshape(-1,1);ea,eg=self.na**2,self.ng**2
        rs=(b-bg)/(b+bg);rp=(ea*bg-eg*b)/(ea*bg+eg*b)
        xx=np.empty((r,r),complex);zz=np.empty_like(xx)
        for j in range(r):
            v=np.broadcast_to(basis[:,j],(self.n*self.n,self.nz))
            d,_,ref=ax.apply(v)
            gx=.5*(-1j*b/(2*ea)*(d+rp*ref)-1j*self.k0**2/(2*b)*(d+rs*ref))
            gz=-1j*q*q/(2*ea*b)*(d-rp*ref)
            xx[:,j]=basis.conj().T@np.mean(gx,axis=0)
            zz[:,j]=basis.conj().T@(np.mean(gz,axis=0)-basis[:,j]/ea)
        local=self.chi[:self.space.width,:self.space.width][self.space.mask]
        groups=[];eye=np.eye(r)
        for value in np.unique(local):
            selected=local==value
            groups.append((selected,np.linalg.inv(eye-value*xx),np.linalg.inv(eye-value*zz)))
        self.preconditioner_build_seconds=time.perf_counter()-started
        def apply(vector):
            v=vector.reshape(3,r,self.space.points);out=np.empty_like(v)
            for selected,ix,iz in groups:
                for component in (0,1):out[component][:,selected]=ix@v[component][:,selected]
                out[2][:,selected]=iz@v[2][:,selected]
            return out.ravel()
        return apply

    def _outgoing(self):
        if self.execution=='projected':return self._outgoing_projected()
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
        return self._store_radiation(ts,tp,us,up)

    def _store_radiation(self,ts,tp,us,up):
        b,bg=self.ba,self.bg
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

    def _coefficient_response(self,coefficients):
        started=time.perf_counter();result=self.projected.apply(coefficients)
        self.response_calls+=1;self.response_seconds+=time.perf_counter()-started
        return result

    def _solve_projected(self,tol,max_iterations):
        bg=self.amplitude*(np.exp(1j*self.k0*self.na*self.z)+self.r0*np.exp(-1j*self.k0*self.na*self.z))
        local=self.chi[:self.space.width,:self.space.width][self.space.mask]
        rhs=np.zeros((3,self.space.rank,self.space.points),complex)
        pol=0 if self.polarization_axis=='x'else 1
        rhs[pol]=(self.space.basis.conj().T@bg)[:,None]*local
        flat=rhs.ravel();history=[];action_seconds=0.;action_calls=0
        def action(v):
            nonlocal action_seconds,action_calls
            started=time.perf_counter();coeff=self.space.expand_coefficients(v)
            result=v-self.space.restrict_coefficients(self.chi*self._coefficient_response(coeff))
            action_seconds+=time.perf_counter()-started;action_calls+=1
            return result
        op=LinearOperator((flat.size,flat.size),matvec=action,dtype=complex)
        diagonal=self.space.diagonal(self.chi,self.na**2)
        pre_action=self._column_preconditioner()if self.preconditioner_kind=='column'else lambda v:v/diagonal
        pre=LinearOperator(op.shape,matvec=pre_action,dtype=complex)
        started=time.perf_counter()
        if np.linalg.norm(flat)==0:solution=np.zeros_like(flat);info=0
        else:solution,info=gmres(op,flat,M=pre,x0=self.initial_coefficients,rtol=tol,atol=0,restart=self.gmres_restart,
            maxiter=max(1,int(np.ceil(max_iterations/self.gmres_restart))),callback=history.append,callback_type='pr_norm')
        iteration_seconds=time.perf_counter()-started
        residual=float(np.linalg.norm(action(solution)-flat)/max(np.linalg.norm(flat),1e-300))
        self.coefficients=solution
        started=time.perf_counter();coeff=self.space.expand_coefficients(solution)
        fourier=np.fft.fft2(coeff,axes=(-2,-1));numerator=denominator=0.
        for layer in range(self.nz):
            current=np.einsum('r,cryx->cyx',self.space.basis[layer],coeff)
            error=current-self.chi*self.projected.layer(fourier,layer)
            source=self.chi*bg[layer];error[pol]-=source
            numerator+=float(np.vdot(error,error).real);denominator+=float(np.vdot(source,source).real)
        full_residual=float(np.sqrt(numerator/max(denominator,1e-300)))
        diagnostic_seconds=time.perf_counter()-started
        self.solve_info={'converged':bool(info==0 and residual<10*tol),'relative_residual':residual,
            'iterations':len(history),'gmres_info':int(info),'residual_history':[float(v)for v in history],
            'reference_fields_used':False,'unknowns':int(flat.size),'source':'Independent3D projected-layered-VIE prototype',
            'discretization':'Same lateral collocation and axial Galerkin basis; no physicalz current expansion',
            'structure_model_validated':False,'production_authorized':False,'axial_kernel':'projected',
            'response_calls':self.response_calls,'response_seconds':self.response_seconds,
            'mean_response_seconds':self.response_seconds/max(self.response_calls,1),
            'action_calls':action_calls,'mean_action_seconds':action_seconds/max(action_calls,1),
            'iteration_seconds':iteration_seconds,'full_residual_seconds':diagnostic_seconds,
            'axial_kernel_storage_bytes':self.projected.storage_bytes,'unique_radius_count':len(self.projected.axial.b),
            'full_equation_relative_residual':full_residual,'full_grid_unknowns':3*self.nz*self.n*self.n,
            'material_only':self.space.material_only,'mirror':self.space.mirror,'axial_basis_size':self.space.rank,
            'gmres_restart':self.gmres_restart,'unknown_vector_bytes':int(flat.nbytes),'nyquist_policy':self.nyquist_policy,
            'preconditioner':self.preconditioner_kind,'preconditioner_build_seconds':self.preconditioner_build_seconds,
            'estimated_workspace_bytes':self.estimated_workspace_bytes,'physical_current_expanded':False}
        if not self.solve_info['converged']:raise RuntimeError(f'GridVIE GMRES did not converge: {info},residual={residual:g}')

    def _projected_column_preconditioner(self):
        started=time.perf_counter();r=self.space.rank
        weights=np.bincount(self.projected.lookup)/self.n**2
        gt,gp,_,_,gz=self.projected.axial.operators
        xx=np.einsum('m,mij->ij',weights,(gt+gp)/2)
        zz=np.einsum('m,mij->ij',weights,gz)-np.eye(r)/self.na**2
        local=self.chi[:self.space.width,:self.space.width][self.space.mask];groups=[];eye=np.eye(r)
        for value in np.unique(local):groups.append((local==value,np.linalg.inv(eye-value*xx),np.linalg.inv(eye-value*zz)))
        self.preconditioner_build_seconds=time.perf_counter()-started
        def apply(vector):
            v=vector.reshape(3,r,self.space.points);out=np.empty_like(v)
            for selected,ix,iz in groups:
                for component in(0,1):out[component][:,selected]=ix@v[component][:,selected]
                out[2][:,selected]=iz@v[2][:,selected]
            return out.ravel()
        return apply

    def _outgoing_projected(self):
        coeff=self.space.expand_coefficients(self.coefficients)
        pf=np.fft.fft2(coeff,axes=(-2,-1)).reshape(3,self.space.rank,-1).transpose(0,2,1)/self.n**2
        result=np.empty((4,self.n*self.n),complex);ea,eg=self.na**2,self.ng**2
        for start in range(0,self.n*self.n,self.frequency_block):
            sl=slice(start,start+self.frequency_block);ids=self.projected.lookup[sl]
            b=self.ba.ravel()[sl];bg=self.bg.ravel()[sl];q=self.q.ravel()[sl]
            x=self.ux.ravel()[sl,None];y=self.uy.ravel()[sl,None]
            pp=x*pf[0,sl]+y*pf[1,sl];ps=-y*pf[0,sl]+x*pf[1,sl];pz=pf[2,sl]
            wd,wu,wr=self.projected.radiation[:,ids]
            dot=lambda weights,value:np.sum(weights*value,axis=-1)
            rs=(b-bg)/(b+bg);rp=(ea*bg-eg*b)/(ea*bg+eg*b)
            result[0,sl]=-1j*self.k0**2/(b+bg)*dot(wd,ps)
            result[1,sl]=-1j*bg/(ea*bg+eg*b)*dot(wd,b[:,None]*pp+q[:,None]*pz)
            result[2,sl]=-1j*self.k0**2/(2*b)*dot(wu+rs[:,None]*wr,ps)
            result[3,sl]=-1j/(2*ea)*(dot(wu,b[:,None]*pp-q[:,None]*pz)+rp*dot(wr,b[:,None]*pp+q[:,None]*pz))
        return self._store_radiation(*(v.reshape(self.n,self.n)for v in result))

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
