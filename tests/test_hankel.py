import importlib
import numpy as np


def test_modal_hankel_propagates_exact_finite_beam():
    assert importlib.util.find_spec('vector_hankel') is not None
    from vector_hankel import propagate_modes
    from illumination import beam_modes,MODES
    from configuration import load_config
    cfg=load_config('config.json')
    r=np.linspace(0,3e-6,401); z0=300e-9; dz=350e-9
    E,H=beam_modes(r,z0,cfg)
    ro=np.linspace(0,1.3e-6,81)
    ep,hp=propagate_modes(dict(r_m=r,E=E,H=H,modes=MODES),dz,cfg,ro)
    er,hr=beam_modes(ro,z0+dz,cfg)
    assert np.linalg.norm(ep-er)/np.linalg.norm(er)<0.002
    assert np.linalg.norm(hp-hr)/np.linalg.norm(hr)<0.002


def test_hankel_grazing_branch_preserves_spectral_transversality():
    from vector_hankel import HankelASM
    from illumination import beam_modes,MODES
    from configuration import load_config
    cfg=load_config('config.json')
    count=2*cfg['propagation']['grid_size']*cfg['propagation']['zero_padding_factor']+1
    # Set vacuum k exactly on an interior sampled q to exercise the branch point.
    index=256
    qmax=np.pi/(cfg['propagation']['grid_step_nm']*1e-9)
    q=np.linspace(0,qmax,count)
    cfg['illumination']['wavelength_nm']=2*np.pi/q[index]*1e9
    r=np.linspace(0,3e-6,601); E,H=beam_modes(r,300e-9,cfg)
    asm=HankelASM(dict(r_m=r,E=E,H=H,modes=MODES),cfg)
    for forward,_ in asm.spectra:
        ez=asm.q*asm.inv*forward[0]
        residual=-asm.q*forward[0]+asm.kz*ez
        assert np.linalg.norm(residual)/np.linalg.norm(asm.q*forward[0])<1e-12
