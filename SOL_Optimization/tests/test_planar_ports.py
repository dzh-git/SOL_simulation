"""Fixed physical normalization for the opt-in 2D source repair."""
import importlib
import importlib.util
import numpy as np
import pytest


def port_module():
    assert importlib.util.find_spec('solopt.comsol_backend.planar_ports') is not None, '2D port source repair is missing'
    return importlib.import_module('solopt.comsol_backend.planar_ports')


def test_2d_te_port_prescribes_physical_ey_with_z0_phase_and_power_per_length():
    from solopt.configuration import load_config
    cfg=load_config('configs/dimensional_strip_reference.json')
    stats={'dimension':2,'periodic_boundaries':True,'width_m':200e-9,'top_m':400e-9,'bottom_m':-250e-9}
    plan=port_module().planar_port_plan(cfg,stats,'TE')
    assert plan['native_electric_direction']==[0.,0.,-1.]
    assert plan['physical_electric_direction']==[0.,1.,0.]
    assert plan['prescribed_incident_power_W_per_m']==pytest.approx(2.654418727984993e-10,rel=1e-10)
    assert plan['source_phase_rad']==pytest.approx(6.20561511820206)
    assert plan['source_amplitude_at_port']==pytest.approx([.996992941167792,-.07749242067193099])
    assert plan['expected_propagating_orders']=={'air':[0],'substrate':[-1,0,1]}
    assert plan['active_selection']=='physical_domains'


def test_2d_ports_reject_3d_and_nonperiodic_models_before_api_changes():
    from solopt.configuration import load_config
    cfg=load_config('configs/dimensional_strip_reference.json')
    stats={'dimension':3,'periodic_boundaries':True,'width_m':200e-9,'top_m':400e-9,'bottom_m':-250e-9}
    with pytest.raises(ValueError,match='2D periodic'):port_module().planar_port_plan(cfg,stats,'TE')
    stats.update(dimension=2,periodic_boundaries=False)
    with pytest.raises(ValueError,match='2D periodic'):port_module().planar_port_plan(cfg,stats,'TE')


def test_2d_periodic_orders_are_all_propagating_and_reject_grazing():
    module=port_module()
    assert module.planar_propagating_orders(200e-9,405e-9,2.544217266837)==[-1,0,1]
    with pytest.raises(ValueError,match='grazing'):module.planar_propagating_orders(405e-9,405e-9,1.)


def test_te_audit_runner_preserves_source_gate_and_requires_flat_pass_before_strip(tmp_path):
    assert importlib.util.find_spec('tools.check_2d_te_source') is not None, '2D source audit runner is missing'
    from tools.check_2d_te_source import validate_scope,diagnostic_passed
    from solopt.configuration import load_config,write_json
    cfg=load_config('configs/dimensional_strip_reference.json')
    with pytest.raises(ValueError,match='flat'):validate_scope(cfg,'010',None)
    flat=tmp_path/'flat.json'
    write_json(flat,{'pattern':'000','passed':False})
    with pytest.raises(ValueError,match='flat'):validate_scope(cfg,'010',flat)
    cfg['resources']['reserve_ram_gb']=1.
    with pytest.raises(ValueError,match='resources'):validate_scope(cfg,'000',None)
    passing={'power_passed':True,'grids':[{'source_checks':[{'passed':True}],
        'reference_checks':[{'passed':True}],'propagation_check':{'passed':True}}]}
    assert diagnostic_passed(passing)
    passing['grids'][0]['source_checks'][0]['passed']=False
    assert not diagnostic_passed(passing)
