"""Exact material/mirror coordinate restriction and optional axial Galerkin basis."""
import numpy as np


class CurrentSpace:
    def __init__(self,fraction,nz,*,material_only=False,mirror=False,polarization_axis='x',basis_size=None,axial_basis=None):
        a=np.asarray(fraction,float)
        if a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all():raise ValueError('Finite square material grid required')
        if type(nz)!=int or nz<1:raise ValueError('Positive axial count required')
        if polarization_axis not in ('x','y'):raise ValueError('Cartesian polarization required')
        r=nz if basis_size is None else basis_size
        if axial_basis is not None:
            supplied=np.asarray(axial_basis,complex)
            if supplied.ndim!=2 or supplied.shape[0]!=nz or not np.isfinite(supplied).all():raise ValueError('Finite(nz,rank) axial basis required')
            r=supplied.shape[1]
            if basis_size is not None and basis_size!=r:raise ValueError('Axial basis size mismatch')
            if np.linalg.matrix_rank(supplied)!=r:raise ValueError('Axial basis columns must be independent')
        if type(r)!=int or not 1<=r<=nz:raise ValueError('Axial basis size must be1..nz')
        self.n=len(a);self.nz=nz;self.rank=r;self.mirror=bool(mirror);self.material_only=bool(material_only)
        if mirror:
            if self.n%2:raise ValueError('Mirror compression requires an even grid')
            if not np.allclose(a,a[::-1],atol=1e-13,rtol=0) or not np.allclose(a,a[:,::-1],atol=1e-13,rtol=0):
                raise ValueError('Material must obey both mirror symmetries')
        self.width=self.n//2 if mirror else self.n
        self.mask=(a[:self.width,:self.width]>0) if material_only else np.ones((self.width,self.width),bool)
        self.points=int(self.mask.sum());self.size=3*r*self.points
        self.sx=np.array([1,-1,-1] if polarization_axis=='x' else [-1,1,1])[:,None,None,None]
        self.sy=np.array([1,-1,1] if polarization_axis=='x' else [-1,1,-1])[:,None,None,None]
        self.identity_basis=axial_basis is None and r==nz
        if axial_basis is not None:self.basis=np.linalg.qr(supplied,mode='reduced')[0]
        elif r==nz:self.basis=np.eye(nz)
        else:
            x=2*(np.arange(nz)+.5)/nz-1
            self.basis=np.linalg.qr(np.polynomial.legendre.legvander(x,r-1),mode='reduced')[0]

    def expand_coefficients(self,v):
        v=np.asarray(v,complex)
        if v.size!=self.size:raise ValueError('Unknown vector size mismatch')
        q=np.zeros((3,self.rank,self.width,self.width),complex);q[:,:,self.mask]=v.reshape(3,self.rank,self.points)
        if self.mirror:
            q=np.concatenate([q,self.sx*q[...,::-1]],axis=-1)
            q=np.concatenate([q,self.sy*q[...,::-1,:]],axis=-2)
        return q

    def restrict_coefficients(self,coefficients):
        q=np.asarray(coefficients)
        if q.shape!=(3,self.rank,self.n,self.n):raise ValueError('Coefficient grid mismatch')
        return q[:,:,:self.width,:self.width][:,:,self.mask].ravel()

    def expand(self,v):
        q=self.expand_coefficients(v)
        return q if self.identity_basis else np.einsum('zr,cryx->czyx',self.basis,q,optimize=True)

    def restrict(self,field):
        f=np.asarray(field)
        if f.shape!=(3,self.nz,self.n,self.n):raise ValueError('Physical current grid mismatch')
        q=f if self.identity_basis else np.einsum('zr,czyx->cryx',self.basis.conj(),f,optimize=True)
        return self.restrict_coefficients(q)

    def diagonal(self,chi,eps_air):
        local=(1+chi[:self.width,:self.width][self.mask]/(3*eps_air))
        return np.broadcast_to(local,(3,self.rank,self.points)).ravel()
