import numpy as np
import pytest
from scipy.constants import c,mu_0
from solopt.propagation.observables import DownwardOrders


def spectrum():
    orders=np.array([[0,0],[2,-3],[-4,1],[1,4]])
    q=2*np.pi*orders/16e-6;k=2*np.pi*2.5/405e-9;b=np.sqrt(k*k-(q*q).sum(axis=1))
    e=np.array([[1.,.2j,.3,-.1j],[.1j,.2,-.1,.15j],[0,0,0,0]],complex)
    e[2]=(q[:,0]*e[0]+q[:,1]*e[1])/b
    h=np.cross(np.stack([q[:,0],q[:,1],-b],axis=0).T,e.T).T/(2*np.pi*c/405e-9*mu_0)
    return DownwardOrders.from_components(q[:,0],q[:,1],e,h,16e-6,405e-9,2.5,100e-9)


@pytest.mark.parametrize('shape',[(9,9),(10,12)])
def test_sparse_order_CZT_matches_direct_on_physical_origin_for_odd_and_even_grids(shape):
    s=spectrum();x=(np.arange(37)+.5)*1.2e-6/37-.6e-6;y=(np.arange(31)+.5)*1.4e-6/31-.7e-6
    a=s.fields_at(350e-6,x,y,method='direct')
    b=s.fields_at(350e-6,x,y,method='czt',spectral_shape=shape)
    for aa,bb in zip(a,b):np.testing.assert_allclose(aa,bb,rtol=1e-10,atol=1e-11)


def test_CZT_refuses_noninteger_modes_or_aliasing_small_grid():
    s=spectrum();s.qx[1]+=.1
    with pytest.raises(ValueError,match='integer'):s.fields_at(350e-6,[0.,1e-9],[0.,1e-9],method='czt')
    s=spectrum()
    with pytest.raises(ValueError,match='alias'):s.fields_at(350e-6,[0.,1e-9],[0.,1e-9],method='czt',spectral_shape=(3,3))


def test_CZT_rejects_duplicate_integer_bins_after_rounding():
    s=spectrum();s.qx[1]=s.qx[0]+1e-6;s.qy[1]=s.qy[0]
    with pytest.raises(ValueError,match='Duplicate'):s.fields_at(350e-6,[0.,1e-9],[0.,1e-9],method='czt')


def test_CZT_memory_guard_counts_mixed_source_target_intermediate(monkeypatch):
    from types import SimpleNamespace
    from solopt.propagation import spectral_grid
    period=160e-6;w=405e-9;n=2.544217266837;q=2*np.pi*1000/period
    k=2*np.pi*n/w;b=np.sqrt(k*k-q*q);om=2*np.pi*c/w*mu_0
    e=np.array([[1.],[0.],[0.]],complex);h=np.array([[0.],[-b/om],[-q/om]],complex)
    s=DownwardOrders.from_components([0.],[q],e,h,period,w,n,100e-9)
    monkeypatch.setattr(spectral_grid.psutil,'virtual_memory',lambda:SimpleNamespace(available=100e9))
    monkeypatch.setattr(spectral_grid.PeriodicPropagator,'_zoom',lambda *args:pytest.fail('Unsafe mixed-dimension allocation reached'))
    with pytest.raises(MemoryError):s.fields_at(350e-6,np.linspace(-1e-6,1e-6,200000),[0.],method='czt')
