import importlib
import numpy as np
import pytest


def test_fwhm_interpolation_and_no_crossing():
    assert importlib.util.find_spec('analysis') is not None
    from analysis import fwhm
    x=np.linspace(-2,2,1001)
    assert fwhm(x,np.exp(-2*x*x)) == pytest.approx(np.sqrt(2*np.log(2)),rel=1e-4)
    assert fwhm(x,np.ones_like(x)) is None


def test_no_focus_for_flat_or_boundary_peak():
    assert importlib.util.find_spec('analysis') is not None
    from analysis import find_focus
    z=np.linspace(1,10,101)
    assert find_focus(z,np.ones(101),1.,1.15,0.05) is None
    assert find_focus(z,np.linspace(1,3,101),1.,1.15,0.05) is None
    v=1+3*np.exp(-(z-5)**2)
    assert z[find_focus(z,v,1.,1.15,0.05)] == pytest.approx(5,abs=0.1)


def test_fwhm_of_selected_peak_does_not_use_larger_boundary_value():
    from analysis import fwhm
    x=np.arange(9.)
    values=np.array([20,2,0,2,4,2,0,1,2])
    assert fwhm(x,values,peak_index=4)==pytest.approx(2.)


def test_focus_filters_all_candidates_before_choosing():
    from analysis import find_focus
    z=np.arange(9.)
    axis=np.array([0,1,4,1,0,1,3,1,0.])
    plane_peaks=axis.copy(); plane_peaks[2]=10
    assert find_focus(z,axis,1.,1.15,0.05,plane_peaks=plane_peaks,min_dominance=0.9)==6


def test_analysis_refuses_stale_propagation_parameters(tmp_path):
    from analysis import validate_analysis_provenance
    from configuration import load_config,write_json
    import copy
    cfg=load_config('config.json'); write_json(tmp_path/'propagation_config.json',cfg)
    bad=copy.deepcopy(cfg); bad['propagation']['focus_min_enhancement']=2.
    with pytest.raises(ValueError,match='propagate'): validate_analysis_provenance(tmp_path,bad)
    good=copy.deepcopy(cfg); good['propagation']['signal_radius_nm']=200.
    validate_analysis_provenance(tmp_path,good)
