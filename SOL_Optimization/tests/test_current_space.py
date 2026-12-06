import numpy as np
import pytest
from solopt.coupling.current_space import CurrentSpace


def mask(n=8):
    x=(np.arange(n)+.5)/n-.5
    return (np.hypot(x[:,None],x[None,:])<.4).astype(float)


def test_material_mirror_codec_is_exact_and_obeys_physical_parities():
    space=CurrentSpace(mask(),12,material_only=True,mirror=True,polarization_axis='x')
    rng=np.random.default_rng(4);v=rng.normal(size=space.size)+1j*rng.normal(size=space.size)
    full=space.expand(v)
    np.testing.assert_allclose(space.restrict(full),v,atol=2e-14)
    np.testing.assert_allclose(full[...,::-1],full*np.array([1,-1,-1])[:,None,None,None])
    np.testing.assert_allclose(full[...,::-1,:],full*np.array([1,-1,1])[:,None,None,None])
    assert np.max(abs(full[...,mask()==0]))==0
    assert space.size<full.size/4


def test_axial_basis_projection_is_orthonormal_and_exact_on_its_subspace():
    space=CurrentSpace(mask(),24,material_only=True,mirror=True,basis_size=8)
    rng=np.random.default_rng(8);v=rng.normal(size=space.size)+1j*rng.normal(size=space.size)
    np.testing.assert_allclose(space.basis.T@space.basis,np.eye(8),atol=1e-14)
    np.testing.assert_allclose(space.restrict(space.expand(v)),v,rtol=1e-13,atol=1e-13)


def test_mirror_rejects_asymmetric_material_and_odd_grid():
    a=mask();a[0,0]=.1
    with pytest.raises(ValueError,match='mirror'):CurrentSpace(a,8,mirror=True)
    with pytest.raises(ValueError,match='even'):CurrentSpace(mask(7),8,mirror=True)


def test_complex_axial_basis_uses_hermitian_projection_and_full_rank_is_not_identity():
    rng=np.random.default_rng(11)
    for rank in(4,8):
        basis=rng.normal(size=(8,rank))+1j*rng.normal(size=(8,rank))
        space=CurrentSpace(mask(),8,material_only=True,mirror=True,axial_basis=basis)
        value=rng.normal(size=space.size)+1j*rng.normal(size=space.size)
        np.testing.assert_allclose(space.restrict(space.expand(value)),value,rtol=1e-13,atol=1e-13)
        assert not space.identity_basis
