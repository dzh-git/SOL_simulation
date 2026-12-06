"""Axial Galerkin operators cached by radius, applied in frequency blocks.

Only bounded axial kernel blocks are formed during construction. Currents,
FFT arrays and iterates stay in rank coordinates; layer diagnostics stream.
"""
import numpy as np


class AxialProjection:
    def __init__(self,beta,bg,q,k0,ea,eg,basis,dz,chunk_size=128):
        self.b,self.bg,self.q=[np.asarray(v,complex)for v in(beta,bg,q)]
        self.basis=np.asarray(basis,complex);self.dz=float(dz)
        self.k0,self.ea,self.eg=float(k0),float(ea),float(eg)
        if (self.b.ndim!=1 or self.bg.shape!=self.b.shape or self.q.shape!=self.b.shape or
            not self.b.size or not all(np.isfinite(v).all()for v in(self.b,self.bg,self.q)) or
            np.any(self.b==0)or np.any(self.bg==0)or np.any(self.b.imag>0)):
            raise ValueError('Finite nonzero outgoing modal roots required')
        if self.basis.ndim!=2 or not 1<=self.basis.shape[1]<=len(self.basis) or not np.isfinite(self.basis).all():
            raise ValueError('Finite axial basis required')
        self.nz,self.rank=self.basis.shape
        if not np.allclose(self.basis.conj().T@self.basis,np.eye(self.rank),rtol=0,atol=2e-12):
            raise ValueError('Axial basis must be orthonormal')
        if not np.isfinite([k0,ea,eg,dz]).all()or min(k0,ea,eg,dz)<=0 or type(chunk_size)!=int or chunk_size<1:
            raise ValueError('Positive physical parameters and chunk size required')
        self.chunk_size=chunk_size;self.z=(np.arange(self.nz)+.5)*dz
        self.operators=tuple(np.empty((len(self.b),self.rank,self.rank),complex)for _ in range(5))
        for start in range(0,len(self.b),chunk_size):
            sl=slice(start,start+chunk_size)
            for dest,g in zip(self.operators,self._rows(sl,self.z)):
                dest[sl]=self.basis.conj().T@g@self.basis

    @property
    def storage_bytes(self):return sum(v.nbytes for v in self.operators)

    def _rows(self,sl,observation):
        b=self.b[sl,None,None];bg=self.bg[sl,None,None];q=self.q[sl,None,None]
        z=np.asarray(observation)[:,None];source=self.z[None,:]
        distance=abs(z-source);minimum=np.minimum(z,source)
        integral=-np.expm1(-1j*b*self.dz)/(1j*b)
        direct=np.exp(-1j*b*np.maximum(distance-self.dz/2,0))*integral
        reflected=np.exp(-1j*b*(z+source-self.dz/2))*integral
        minus=direct*(-np.expm1(-2j*b*minimum))
        # At a collocation self-cell |z-z'| has a cusp. Keep its exact split
        # integral and evaluate D-R without near-grazing cancellation.
        diagonal=distance==0
        half=-np.expm1(-1j*b*self.dz/2)/(1j*b)
        direct=np.where(diagonal,2*half,direct)
        stable_self=half*(-np.expm1(-1j*b*(2*z-self.dz/2))-np.expm1(-2j*b*z))
        minus=np.where(diagonal,stable_self,minus)
        sign=np.sign(z-source);den=self.ea*bg+self.eg*b
        rp=(self.ea*bg-self.eg*b)/den
        return (-1j*self.k0**2/(2*b)*minus-1j*self.k0**2/(b+bg)*reflected,
            -1j*b/(2*self.ea)*(direct+rp*reflected),
            1j*q/(2*self.ea)*(sign*direct-rp*reflected),
            1j*q/(2*self.ea)*(sign*direct+rp*reflected),
            -1j*q*q/(2*self.ea*b)*minus-1j*q*q*self.eg/(self.ea*den)*reflected)

    def layer_operators(self,index):
        if type(index)!=int or not 0<=index<self.nz:raise ValueError('Valid axial layer required')
        result=tuple(np.empty((len(self.b),self.rank),complex)for _ in range(5))
        for start in range(0,len(self.b),self.chunk_size):
            sl=slice(start,start+self.chunk_size)
            for dest,g in zip(result,self._rows(sl,self.z[index:index+1])):dest[sl]=(g@self.basis)[:,0,:]
        return result

    def radiation_weights(self):
        """Integrals against Q, without conjugation, for down/up/image waves."""
        out=np.empty((3,len(self.b),self.rank),complex);height=self.nz*self.dz
        for start in range(0,len(self.b),self.chunk_size):
            sl=slice(start,start+self.chunk_size);b=self.b[sl,None]
            for i,distance in enumerate((self.z,height-self.z,height+self.z)):
                integral=np.exp(-1j*b*(distance-self.dz/2))*(-np.expm1(-1j*b*self.dz))/(1j*b)
                out[i,sl]=integral@self.basis
        return out


class ProjectedResponse:
    def __init__(self,owner,block_size=2048):
        if type(block_size)!=int or block_size<1:raise ValueError('Positive frequency block size required')
        self.owner=owner;self.block_size=block_size;self.n=owner.n;self.rank=owner.space.rank
        freq=np.rint(np.fft.fftfreq(self.n)*self.n).astype(np.int64)
        radius=freq[:,None]**2+freq[None,:]**2
        _,first,self.lookup=np.unique(radius.ravel(),return_index=True,return_inverse=True)
        self.axial=AxialProjection(owner.ba.ravel()[first],owner.bg.ravel()[first],owner.q.ravel()[first],
            owner.k0,owner.na**2,owner.ng**2,owner.space.basis,owner.dz)
        self.radiation=self.axial.radiation_weights()

    @property
    def storage_bytes(self):return self.axial.storage_bytes+self.radiation.nbytes+self.lookup.nbytes

    def fourier_response(self,fourier,layer=None):
        o=self.owner;n=self.n;r=self.rank
        if fourier.shape!=(3,r,n,n):raise ValueError('Rank Fourier grid mismatch')
        value=fourier.reshape(3,r,-1).transpose(0,2,1)
        operators=self.axial.operators if layer is None else tuple(a[:,None,:]for a in self.axial.layer_operators(layer))
        rout=r if layer is None else 1;out=np.empty((3,n*n,rout),complex)
        ux=o.ux.ravel();uy=o.uy.ravel()
        for start in range(0,n*n,self.block_size):
            sl=slice(start,start+self.block_size);ids=self.lookup[sl]
            matrices=[g[ids]for g in operators];fx,fy,fz=value[:,sl]
            x,y=ux[sl,None],uy[sl,None]
            product=lambda g,v:(g@v[...,None])[...,0]
            pp=x*fx+y*fy;ss=-y*fx+x*fy
            ep=product(matrices[1],pp)+product(matrices[2],fz)
            es=product(matrices[0],ss)
            ez=product(matrices[3],pp)+product(matrices[4],fz)
            answer=np.array([x*ep-y*es,y*ep+x*es,ez])
            if o.nyquist_policy=='symmetric' and n%2==0:
                index=np.arange(start,min(start+self.block_size,n*n));ax=(index%n!=n//2);ay=(index//n!=n//2)
                mask=~(ax&ay)
                if np.any(mask):
                    a,b=fx[mask],fy[mask];c=fz[mask];xx,yy=x[mask],y[mask]
                    keepx,keepy=ax[mask,None],ay[mask,None];xy=keepx*keepy
                    gt,gp,gpz,gzp,gzz=[g[mask]for g in matrices]
                    answer[0,mask]=xx*xx*product(gp,a)+yy*yy*product(gt,a)+xy*xx*yy*product(gp-gt,b)+keepx*xx*product(gpz,c)
                    answer[1,mask]=yy*yy*product(gp,b)+xx*xx*product(gt,b)+xy*xx*yy*product(gp-gt,a)+keepy*yy*product(gpz,c)
                    answer[2,mask]=keepx*xx*product(gzp,a)+keepy*yy*product(gzp,b)+product(gzz,c)
            out[:,sl]=answer
        if layer is None:out[2]-=value[2]/o.na**2
        else:out[2,:,0]-=value[2]@o.space.basis[layer]/o.na**2
        return out.transpose(0,2,1).reshape(3,rout,n,n)

    def apply(self,coefficients):
        return np.fft.ifft2(self.fourier_response(np.fft.fft2(coefficients,axes=(-2,-1))),axes=(-2,-1))

    def layer(self,fourier,index):
        return np.fft.ifft2(self.fourier_response(fourier,layer=index),axes=(-2,-1))[:,0]
