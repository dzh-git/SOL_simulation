import numpy as np
import pytest
from solopt.nearfield import thin_preview
from solopt.comsol_backend.background import uniform_transmitted
from solopt.configuration import default_config,normalized


def small_config():
    cfg=default_config();cfg['physics']['substrate_model']='halfspace'
    cfg['geometry'].update(period_um=.2,cell_width_nm=50.)
    cfg['target']['disk_diameters_nm']=[50.,100.]
    return normalized(cfg)


def test_uniform_raised_surface_retains_exact_phase_reference():
    cfg=small_config();cfg['physics']['substrate_n']=2.544217266837
    values=thin_preview.transmission_values(cfg)
    e0,_=uniform_transmitted(0.,cfg,0.)
    e1,_=uniform_transmitted(0.,cfg,cfg['si']['height_m'])
    assert values[0]==pytest.approx(e0[0]);assert values[1]==pytest.approx(e1[0])


def test_square_preview_requires_explicit_research_scope():
    cfg=small_config();cfg['geometry']['binary_pattern']='1'*3
    with pytest.raises(ValueError,match='research'):
        thin_preview.square_preview(cfg,32,np.array([-.1e-6,.1e-6]),research=False)


def test_uniform_blank_preview_matches_analytic_transmission_at_design_depth():
    cfg=small_config();cfg['geometry']['binary_pattern']='0'*3
    axis=(np.arange(32)+.5)*1.2e-6/32-.6e-6
    e,h,info=thin_preview.square_preview(cfg,32,axis,research=True)
    ee,hh=uniform_transmitted(cfg['si']['focal_depth_m'],cfg,0.)
    np.testing.assert_allclose(e,np.broadcast_to(ee[:,None,None],e.shape),atol=1e-11)
    np.testing.assert_allclose(h,np.broadcast_to(hh[:,None,None],h.shape),atol=1e-13)
    assert not info['structure_model_validated']


@pytest.mark.parametrize('n',[8,9])
def test_zoom_matches_direct_modes_on_even_and_odd_cell_centers(n):
    axis=np.array([-.19,-.04,.11]);source_start=-.5+.5/n
    f=np.zeros((n,n),complex);f[1,2]=.3+.7j;f[-2,-1]=-.2j
    q=-2*np.pi*np.fft.fftfreq(n,d=1/n)
    exact=np.zeros((3,3),complex)
    for iy,ix in [(1,2),(n-2,n-1)]:
        exact+=f[iy,ix]*np.exp(-1j*(q[iy]*(axis[:,None]-source_start)+q[ix]*(axis[None,:]-source_start)))
    np.testing.assert_allclose(thin_preview._zoom(f,axis,1.,source_start),exact,atol=2e-14)
