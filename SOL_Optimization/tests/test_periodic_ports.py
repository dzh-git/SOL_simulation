import numpy as np
import pytest
from scipy.constants import physical_constants


def test_uniform_port_plan_fixes_global_incident_phase_and_physical_boundaries():
    from solopt.comsol_backend.ports import uniform_port_plan
    from solopt.configuration import load_config
    cfg=load_config('configs/local_validation.json')
    stats={'dimension':3,'top_m':400e-9,'bottom_m':-250e-9,'width_m':.3e-6}
    plan=uniform_port_plan(cfg,stats,'111')
    assert plan['active_selection']=='physical_domains'
    assert plan['source_z_m']==400e-9
    assert plan['outgoing_z_m']==-250e-9
    assert plan['source_amplitude_at_port']==pytest.approx(np.exp(2j*np.pi/405e-9*400e-9))
    z0=physical_constants['characteristic impedance of vacuum'][0]
    assert plan['prescribed_incident_power_W']==pytest.approx(.3e-6**2/(2*z0))
    with pytest.raises(ValueError,match='uniform'):uniform_port_plan(cfg,stats,'010')


def test_propagating_port_orders_include_both_air_and_substrate_channels():
    from solopt.comsol_backend.ports import propagating_orders
    assert propagating_orders(.3e-6,405e-9,1.)==[(0,0)]
    assert set(propagating_orders(.3e-6,405e-9,2.544217266837))=={(m,n) for m in (-1,0,1) for n in (-1,0,1)}
    with pytest.raises(ValueError,match='budget'):propagating_orders(160e-6,405e-9,2.544217266837)


def test_order_reader_accepts_java_string_like_values():
    from solopt.comsol_backend.ports import order_pair
    class JavaString:
        def __init__(self,value):self.value=value
        def __str__(self):return self.value
    class Child:
        def getString(self,key):return JavaString('-1' if key=='mOrder' else '1')
    assert order_pair(Child())==(-1,1)


def test_periodic_side_extent_excludes_inactive_pml_slabs():
    from solopt.comsol_backend.ports import restrict_periodic_sides
    class Selection:
        values={}
        def set(self,key,value):self.values[key]=value
    selections={name:Selection() for name in ('x_low','x_high','y_low','y_high')}
    class Component:
        def selection(self,name):return selections[name]
    stats={'width_m':.3e-6,'bottom_m':-250e-9,'top_m':400e-9}
    restrict_periodic_sides(Component(),stats)
    for selection in selections.values():
        assert -251e-9<selection.values['zmin']<-249e-9
        assert 399e-9<selection.values['zmax']<401e-9


def test_large_port_budget_is_rejected_before_model_creation(tmp_path):
    from solopt.configuration import load_config
    from solopt.comsol_backend.model import build_model
    cfg=load_config('configs/production.json')
    class Client:
        def create(self,*args):raise AssertionError('Expensive model creation must follow resource preflight')
    with pytest.raises(ValueError,match='budget'):
        build_model(Client(),cfg,tmp_path,kind='periodic3d',pattern='1'*1132)
