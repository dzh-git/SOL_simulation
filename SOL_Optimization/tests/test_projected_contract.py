import copy
from pathlib import Path
import numpy as np
import pytest
from scipy.constants import mu_0,c
from solopt.configuration import load_config
from tools.summarize_projected_vie import validate_comparison


def case():
    cfg=load_config(Path(__file__).resolve().parents[1]/'configs/output_disk_200nm.json')
    req={'config':cfg,'pattern':'100','n':48,'nz':24}
    summary={'power':{'incident_power_W':cfg['physics']['incident_n']*cfg['physics']['amplitude_V_per_m']**2*cfg['si']['period_m']**2/(2*mu_0*c)}}
    arrays={'qx':np.array([0.]),'qy':np.array([0.]),'source_depth_m':cfg['si']['extraction_depth_m'],
        'target_depth_m':cfg['si']['focal_depth_m'],'x_m':np.array([0.])}
    return req,summary,arrays


def test_projected_comparator_rejects_changed_physics_despite_identical_field_shape():
    a,s,f=case();b=copy.deepcopy(a);b['config']['physics']['ring_n']+=.01
    with pytest.raises(ValueError,match='physics'):validate_comparison(a,s,f,b,s,f)


def test_projected_comparator_rejects_wrong_Pin_or_actual_plane():
    a,s,f=case();bad=copy.deepcopy(s);bad['power']['incident_power_W']*=1.01
    with pytest.raises(ValueError,match='power'):validate_comparison(a,s,f,a,bad,f)
    bad=copy.deepcopy(f);bad['source_depth_m']+=10e-9
    with pytest.raises(ValueError,match='plane'):validate_comparison(a,s,f,a,s,bad)


def test_projected_comparator_allows_only_grid_change_and_not_order_reindexing():
    a,s,f=case();b=copy.deepcopy(a);b['n']=64
    validate_comparison(a,s,f,b,s,f)
    bad=copy.deepcopy(f);bad['qx']=np.array([1.])
    with pytest.raises(ValueError,match='orders'):validate_comparison(a,s,f,b,s,bad)
