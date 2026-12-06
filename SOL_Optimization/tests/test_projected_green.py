"""Independent Gaussian integrals catch conjugation, self/sign and branch errors."""
import numpy as np
import pytest
from solopt.coupling.projected_green import AxialProjection


def quadrature(beta,bg,q,k0,ea,eg,basis,dz):
    nz=len(basis);z=(np.arange(nz)+.5)*dz
    nodes,weights=np.polynomial.legendre.leggauss(32)
    dense=np.zeros((5,len(beta),nz,nz),complex)
    outgoing=np.zeros((3,len(beta),nz),complex)
    b=beta[:,None];g=bg[:,None];qq=q[:,None];den=ea*g+eg*b;rp=(ea*g-eg*b)/den
    for j,center in enumerate(z):
        for lo,hi in ((center-dz/2,center),(center,center+dz/2)):
            source=(lo+hi)/2+(hi-lo)/2*nodes;w=weights*(hi-lo)/2
            rr=np.exp(-1j*b*(z[:,None,None]+source[None,None,:]))
            dd=np.exp(-1j*b*np.abs(z[:,None,None]-source[None,None,:]))
            minus=dd*(-np.expm1(-2j*b*np.minimum(z[:,None,None],source[None,None,:])))
            sign=np.sign(z[:,None,None]-source[None,None,:])
            values=[-1j*k0*k0/(2*b)*minus-1j*k0*k0/(b+g)*rr,
                -1j*b/(2*ea)*(dd+rp*rr),1j*qq/(2*ea)*(sign*dd-rp*rr),
                1j*qq/(2*ea)*(sign*dd+rp*rr),
                -1j*qq*qq/(2*ea*b)*minus-1j*qq*qq*eg/(ea*den)*rr]
            for k,v in enumerate(values):dense[k,:,:,j]+=np.einsum('zmj,j->mz',v,w)
            for k,distance in enumerate((source,nz*dz-source,nz*dz+source)):
                outgoing[k,:,j]+=np.exp(-1j*b*distance)@w
    projected=np.einsum('zi,kmzw,wj->kmij',basis.conj(),dense,basis)
    return projected,np.einsum('kmz,zr->kmr',outgoing,basis),dense


@pytest.mark.parametrize('nz',[4,12,24])
@pytest.mark.parametrize('rank',[2,4])
@pytest.mark.parametrize('complex_basis',[False,True])
@pytest.mark.parametrize('wavelength',[405e-9,510e-9,633e-9])
def test_projected_kernels_and_outgoing_match_independent36_quadratures(nz,rank,complex_basis,wavelength):
    k0=2*np.pi/wavelength;ng=2.544217266837
    q=k0*np.array([0.,.7,1-2e-12,1+2e-12,1.5,ng-2e-10,ng+2e-10,4.,10.])
    root=lambda v:np.where(v>=0,np.sqrt(v.astype(complex)),-1j*np.sqrt((-v).astype(complex)))
    beta=root(k0*k0-q*q);bg=root((k0*ng)**2-q*q)
    rng=np.random.default_rng(405+nz);b=rng.normal(size=(nz,rank))
    if complex_basis:b=b+1j*rng.normal(size=b.shape)
    basis=np.linalg.qr(b)[0];dz=150e-9/nz
    actual=AxialProjection(beta,bg,q,k0,1.,ng*ng,basis,dz,chunk_size=3)
    expected,weights,dense=quadrature(beta,bg,q,k0,1.,ng*ng,basis,dz)
    for got,want in zip(actual.operators,expected):
        assert np.linalg.norm(got-want)/np.linalg.norm(want)<3e-12
    np.testing.assert_allclose(actual.radiation_weights(),weights,rtol=3e-12,atol=2e-21)
    for layer in(0,nz//2,nz-1):
        want=np.einsum('kmz,zr->kmr',dense[:,:,layer],basis)
        for got,ref in zip(actual.layer_operators(layer),want):np.testing.assert_allclose(got,ref,rtol=4e-11,atol=2e-12)


def test_axial_projection_rejects_nonorthogonal_basis():
    with pytest.raises(ValueError,match='orthonormal'):
        AxialProjection(np.array([1e7]),np.array([2e7]),np.array([0.]),1e7,1.,4.,np.ones((4,2)),1e-9)
