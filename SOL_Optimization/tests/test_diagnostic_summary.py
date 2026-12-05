import numpy as np
from solopt.response_database.store import file_hash
from tools.summarize_diagnostics import source_model_in_project, saved_modes


def test_summary_prefers_local_relocated_model_even_if_original_still_exists(tmp_path):
    original=tmp_path/'original'/'results'/'job'/'solved_TM.mph'
    original.parent.mkdir(parents=True);original.write_bytes(b'old unrelated')
    root=tmp_path/'relocated';local=root/'results'/'job'/'solved_TM.mph'
    local.parent.mkdir(parents=True);local.write_bytes(b'preserved source')
    case={'source_model':str(original),'source_model_sha256':file_hash(local)}
    assert source_model_in_project(root,case)==local


def test_modal_summary_uses_saved_material_and_wavelength():
    from scipy.constants import c,mu_0
    e=np.zeros((3,8,8),complex);e[0]=1
    h=np.zeros_like(e);h[1]=-1.5/(c*mu_0)
    cfg={'physics':{'wavelength_nm':633.,'substrate_n':1.5,'substrate_kappa':0.}}
    modes=saved_modes(np.array([np.r_[e,h]]),1e-6,cfg)
    assert np.isclose(modes[0].beta[0,0],2*np.pi*1.5/633e-9)
    assert np.linalg.norm(modes[0].up_E)<1e-12
