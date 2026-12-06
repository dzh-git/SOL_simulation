import numpy as np
import pytest
from solopt.coupling.axial_green import AxialRecurrence


def dense_integrals(beta,nz,dz):
    z=(np.arange(nz)+.5)*dz;b=beta[:,None,None]
    distance=abs(z[:,None]-z[None,:])
    direct=np.exp(-1j*b*np.maximum(distance-dz/2,0))*(-np.expm1(-1j*b*dz))/(1j*b)
    j=np.arange(nz)
    direct[:,j,j]=(2*(-np.expm1(-1j*beta*dz/2))/(1j*beta))[:,None]
    reflection=np.exp(-1j*b*(z[:,None]+z[None,:]-dz/2))*(-np.expm1(-1j*b*dz))/(1j*b)
    return direct,direct*np.sign(z[:,None]-z[None,:]),reflection


@pytest.mark.parametrize('nz',[1,4,24,32])
def test_recurrence_matches_independent_dense_quadrature_for40_modes(nz):
    rng=np.random.default_rng(405);dz=150e-9/nz
    beta=np.concatenate([np.geomspace(1e-1,2e8,20),-1j*np.geomspace(1e-1,1e11,20)])
    v=rng.normal(size=(3,40,nz))+1j*rng.normal(size=(3,40,nz))
    actual=AxialRecurrence(beta,nz,dz).apply(v)
    for value,kernel in zip(actual,dense_integrals(beta,nz,dz)):
        expected=np.einsum('mij,cmj->cmi',kernel,v)
        # expm1 keeps the independent analytic integrals accurate near grazing;
        # subtracting two nearly equal exponentials is not a valid reference.
        np.testing.assert_allclose(value,expected,rtol=2e-12,atol=2e-21)


def test_recurrence_storage_is_linear_in_modes_not_axial_square():
    a=AxialRecurrence(np.array([1e7,-2e7j]),8,1e-9)
    b=AxialRecurrence(np.array([1e7,-2e7j]),64,1e-9)
    assert a.storage_bytes==b.storage_bytes
