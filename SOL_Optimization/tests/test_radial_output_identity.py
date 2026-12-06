from copy import deepcopy
import pytest
from tools.check_radial_grid_outputs import require_matching_case


def inputs():
    cfg={'physics':{'wavelength_nm':405.,'substrate_n':2.5,'substrate_kappa':0.,'ring_kappa':0.},
         'geometry':{'period_um':2.3,'ring_height_nm':150.,'cell_width_nm':100.,'binary_pattern':'010'},
         'target':{'focal_depth_um':350.},'propagation':{'target_grid_size':128},
         'si':{'period_m':2.3e-6,'extraction_depth_m':100e-9}}
    summary={'solve_info':{'unknowns':3*64*64*24,'converged':True,'reference_fields_used':False},
             'power':{'incident_power_W':1.}}
    return cfg,summary,{'source_grid_requested':64}


@pytest.mark.parametrize('section,key,value',[
    ('physics','wavelength_nm',406.),('physics','substrate_n',2.6),
    ('physics','substrate_kappa',.01),('geometry','ring_height_nm',151.),
    ('target','focal_depth_um',351.),('si','extraction_depth_m',101e-9)])
def test_prior_case_must_match_physics_and_observation_contract(section,key,value):
    cfg,summary,preflight=inputs();expected=deepcopy(cfg)
    require_matching_case(cfg,summary,preflight,expected,'010',64)
    cfg[section][key]=value
    with pytest.raises(ValueError,match='contract'):require_matching_case(cfg,summary,preflight,expected,'010',64)


def test_prior_case_must_have_exact_xy_z_discretization():
    cfg,summary,preflight=inputs();summary['solve_info']['unknowns']=3*64*64*32
    with pytest.raises(ValueError,match='discretization'):require_matching_case(cfg,summary,preflight,cfg,'010',64)
