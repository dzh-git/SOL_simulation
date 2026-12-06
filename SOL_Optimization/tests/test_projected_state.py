from pathlib import Path
import numpy as np
import pytest
from solopt.configuration import load_config
from solopt.coupling.current_space import CurrentSpace
from solopt.coupling.current_state import save_state,load_initial_state
from solopt.coupling.grid_memory import memory_preflight
from solopt.coupling.grid_vie import GridVIE


def config():return load_config(Path(__file__).resolve().parents[1]/'configs/output_disk_200nm.json')


def test_initial_state_interpolates_periodic_cell_centers_and_checks_physics(tmp_path):
    cfg=config();code='111';space=CurrentSpace(np.ones((8,8)),12,material_only=True,mirror=True,basis_size=4)
    x=2*np.pi*((np.arange(8)+.5)/8-.5)
    coeff=np.zeros((3,4,8,8),complex)
    coeff[0]=np.cos(x)[None,None,:]*(1+.3j)*np.arange(1,5)[:,None,None]
    coeff[1]=np.sin(x)[None,:,None]*np.sin(x)[None,None,:]
    coeff[2]=np.sin(x)[None,None,:]*np.cos(x)[None,:,None]
    path=tmp_path/'current.npz';save_state(path,space.restrict_coefficients(coeff),space,cfg,code,'symmetric')
    fine=CurrentSpace(np.ones((16,16)),12,material_only=True,mirror=True,basis_size=4)
    initial=load_initial_state(path,cfg,code,fine,'symmetric');got=fine.expand_coefficients(initial)
    y=2*np.pi*((np.arange(16)+.5)/16-.5)
    want=np.zeros_like(got);want[0]=np.cos(y)[None,None,:]*(1+.3j)*np.arange(1,5)[:,None,None]
    want[1]=np.sin(y)[None,:,None]*np.sin(y)[None,None,:]
    want[2]=np.sin(y)[None,None,:]*np.cos(y)[None,:,None]
    np.testing.assert_allclose(got,want,atol=2e-13)
    cfg['physics']['ring_n']+=.001
    with pytest.raises(ValueError,match='physics'):load_initial_state(path,cfg,code,fine,'symmetric')


def test_preflight_counts_actual_quarter_material_and_separate_Krylov():
    cfg=config();n=8;rank=4
    got=memory_preflight(cfg,'111',n,12,rank,30,True,True,'projected')
    assert got['unknowns']==192
    assert got['unknown_vector_bytes']==3072
    assert got['GMRES_restart_plus4_lower_estimate_bytes']==104448
    assert got['Krylov_basis_and_auxiliary_estimate_bytes']==113664
    assert got['one_full_rank_grid_bytes']==12288
    assert not got['full_physical_grid_allocated']


def test_projected_warm_start_is_only_initial_guess_and_reaches_same_solution():
    cfg=config();kw=dict(period_m=200e-9,wavelength_m=405e-9,height_m=150e-9,incident_index=1.,
        substrate_index=2.544217266837,relief_index=2.544217266837,material_fraction=np.ones((8,8)),
        z_cells=12,material_only=True,mirror=True,basis_size=4,nyquist_policy='symmetric',execution='projected')
    cold=GridVIE(**kw);warm=GridVIE(**kw,initial_coefficients=cold.coefficients)
    np.testing.assert_allclose(cold.tx,warm.tx,atol=2e-10)
    assert warm.solve_info['iterations']<cold.solve_info['iterations']
    assert warm.solve_info['reference_fields_used'] is False
    with pytest.raises(ValueError,match='initial'):GridVIE(**kw,initial_coefficients=np.zeros(3))


def test_save_state_requires_npz_and_cannot_overwrite_implicit_numpy_suffix(tmp_path):
    cfg=config();space=CurrentSpace(np.ones((8,8)),12,material_only=True,mirror=True,basis_size=4)
    path=tmp_path/'state.npz';value=np.ones(space.size,complex)
    save_state(path,value,space,cfg,'111','symmetric');before=path.read_bytes()
    with pytest.raises(ValueError,match='npz'):save_state(tmp_path/'state',2j*value,space,cfg,'111','symmetric')
    assert path.read_bytes()==before


def test_frequency_block_cannot_bypass_whole_run_memory_guard(monkeypatch):
    from solopt.coupling import grid_vie
    def no_allocation(*a,**k):pytest.fail('Unsafe projected-kernel allocation reached')
    monkeypatch.setattr(grid_vie,'ProjectedResponse',no_allocation)
    with pytest.raises(MemoryError):GridVIE(period_m=200e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.544217266837,relief_index=2.544217266837,
        material_fraction=np.zeros((128,128)),z_cells=64,basis_size=64,material_only=True,
        execution='projected',frequency_block=16384)
