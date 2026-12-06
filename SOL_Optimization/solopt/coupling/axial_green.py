"""Exact linear-time application of the retained axial cell integrals.

D is the cell integral of exp(-i beta |z-z'|), S=sign(z-z')D with zero
diagonal, and R is the interface image integral exp(-i beta(z+z')).
No new approximation, axial sampling or self term is introduced.
"""
import numpy as np


class AxialRecurrence:
    def __init__(self,beta,z_cells,dz):
        b=np.asarray(beta,complex)
        if b.ndim!=1 or not b.size or not np.isfinite(b).all() or np.any(b==0) or np.any(b.imag>0):
            raise ValueError('Finite nonzero outgoing beta vector required')
        if type(z_cells)!=int or z_cells<1 or not np.isfinite(dz) or dz<=0:
            raise ValueError('Positive axial cell count and spacing required')
        self.nz=z_cells
        self.r=np.exp(-1j*b*dz)
        self.h=np.exp(-1j*b*dz/2)*(-np.expm1(-1j*b*dz))/(1j*b)
        self.diagonal=2*(-np.expm1(-1j*b*dz/2))/(1j*b)

    @property
    def storage_bytes(self):return sum(v.nbytes for v in (self.r,self.h,self.diagonal))

    def apply(self,values):
        """Return Dv,Sv,Rv for arrays shaped (..., modes, axial cells)."""
        v=np.asarray(values,complex)
        if v.ndim<2 or v.shape[-2:]!=(len(self.r),self.nz) or not np.isfinite(v).all():
            raise ValueError('Finite(...,modes,z_cells) currents required')
        direct=np.empty_like(v);signed=np.empty_like(v);reflected=np.empty_like(v)
        state=np.zeros(v.shape[:-1],complex)
        for i in range(self.nz):
            direct[...,i]=state+self.diagonal*v[...,i]
            signed[...,i]=state
            state=self.r*state+self.h*v[...,i]
        state.fill(0.)
        for i in range(self.nz-1,-1,-1):
            direct[...,i]+=state;signed[...,i]-=state
            state=self.r*state+self.h*v[...,i]
        # The interface image kernel is one outer product, evaluated without
        # storing its two axial factors at every lateral mode.
        state=v[...,-1].copy()
        for i in range(self.nz-2,-1,-1):state=v[...,i]+self.r*state
        power=np.ones_like(self.r)
        for i in range(self.nz):
            reflected[...,i]=self.h*power*state;power*=self.r
        return direct,signed,reflected
