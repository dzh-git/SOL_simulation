import copy
import numpy as np


def sample_beam():
    from configuration import load_config
    from illumination import beam_modes,MODES
    cfg=load_config('config.json')
    r=np.linspace(0,3e-6,121)
    E,H=beam_modes(r,300e-9,cfg)
    return cfg,dict(r_m=r,modes=MODES,E=E,H=H)


def test_chunk_size_does_not_change_complex_hankel_fields():
    from vector_hankel import HankelASM
    cfg,data=sample_beam()
    ro=np.linspace(0,1.2e-6,31)
    small=HankelASM(data,cfg,chunk_size=7)
    large=HankelASM(data,cfg,chunk_size=10000)
    for a,b in zip(small.propagate(250e-9,ro),large.propagate(250e-9,ro)):
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)


def test_large_aperture_auto_spectrum_resolves_radial_extent():
    from vector_hankel import HankelASM
    cfg,data=sample_beam()
    cfg['propagation'].update(grid_size=64,zero_padding_factor=1,hankel_spectral_samples=0,
                              hankel_spectral_oversampling=4.,hankel_qmax_over_k=1.2)
    data['r_m']=np.linspace(0,100e-6,121)
    # This checks sampling/memory setup, not an optical solution for that stretched array.
    asm=HankelASM(data,cfg,chunk_size=16)
    assert np.max(np.diff(asm.q))*data['r_m'][-1]<=np.pi/4*(1+1e-10)
    assert asm.diagnostics['max_kernel_rows']<=16


def test_hankel_config_allows_small_display_window_without_clipping_source():
    from configuration import load_config,validate_config
    cfg=load_config('config.json')
    cfg['propagation'].update(method='hankel',grid_size=128,grid_step_nm=23.,observation_half_width_nm=1300.)
    assert validate_config(cfg)['propagation']['method']=='hankel'


def test_hankel_run_outputs_standard_analysis_artifacts(tmp_path):
    from configuration import write_json
    from vector_hankel import propagate_run
    cfg,data=sample_beam()
    cfg['propagation'].update(method='hankel',grid_size=128,grid_step_nm=23.,z_min_nm=350.,z_max_nm=550.,z_step_nm=100.,
                              hankel_radial_step_nm=25.)
    np.savez_compressed(tmp_path/'near_field.npz',**data,z_m=300e-9,metadata_json='{"source":"analytic unit test, not COMSOL"}')
    write_json(tmp_path/'config_snapshot.json',cfg)
    report=propagate_run(tmp_path,cfg)
    assert report['method']=='vector_modal_hankel'
    with np.load(tmp_path/'propagated.npz') as f:
        assert f['E'].shape==(3,128,128)
        assert f['xz_E2'].shape==(3,128)
        assert np.isfinite(f['H']).all()
    from analysis import analyze_run
    metrics=analyze_run(tmp_path,cfg)
    assert metrics['valid_focus'] is False


def test_legacy_configuration_keeps_fft_and_mesh_defaults(tmp_path):
    from configuration import load_config,write_json
    cfg=load_config('config.json')
    for k in list(cfg['propagation']):
        if k=='method' or k.startswith('hankel_'): del cfg['propagation'][k]
    for k in ['electric_field_order','out_of_core','solver_memory_mb']:
        cfg['simulation'].pop(k,None)
    write_json(tmp_path/'legacy.json',cfg)
    loaded=load_config(tmp_path/'legacy.json')
    assert loaded['propagation']['method']=='fft'
    assert loaded['simulation']['electric_field_order']==2


def test_hankel_override_rejects_aliased_inverse_radial_grid():
    import pytest
    from configuration import load_config,validate_config
    cfg=load_config('config.json')
    cfg['propagation'].update(method='hankel',grid_size=64,grid_step_nm=100.,
                              hankel_qmax_over_k=5.,hankel_radial_step_nm=100.)
    with pytest.raises(ValueError,match='inverse radial'):
        validate_config(cfg)


def test_fft_benchmark_rejects_display_only_grid(tmp_path):
    import pytest
    from vector_hankel import benchmark_run
    cfg,data=sample_beam()
    cfg['propagation'].update(method='hankel',grid_size=128,grid_step_nm=23.)
    np.savez(tmp_path/'near_field.npz',**data,z_m=300e-9)
    with pytest.raises(ValueError,match='full source'):
        benchmark_run(tmp_path,cfg)


def test_spectrum_resolves_long_distance_propagation_phase():
    from vector_hankel import HankelASM
    cfg,data=sample_beam()
    cfg['propagation'].update(z_max_nm=1e6,hankel_qmax_over_k=1.5,hankel_phase_oversampling=4.)
    asm=HankelASM(data,cfg,chunk_size=64)
    dz=(cfg['propagation']['z_max_nm']-cfg['simulation']['extraction_z_nm'])*1e-9
    prop=asm.q<=asm.k
    assert np.max(abs(np.diff(asm.kz[prop])))*dz<=np.pi/4*(1+1e-9)


def test_hankel_rejects_distances_outside_sampled_phase_range():
    import pytest
    from vector_hankel import HankelASM
    cfg,data=sample_beam()
    asm=HankelASM(data,cfg)
    with pytest.raises(ValueError,match='phase'):
        asm.propagate(20e-6,np.array([0.,1e-7]))


def test_sparse_constraint_option_is_explicit_and_validated():
    import pytest
    from configuration import load_config,validate_config
    cfg=load_config('config.json'); cfg['simulation']['constraint_elimination']='sparse'
    assert validate_config(cfg)['simulation']['constraint_elimination']=='sparse'
    cfg['simulation']['constraint_elimination']='ignore_constraints'
    with pytest.raises(ValueError): validate_config(cfg)


def test_scan_grid_never_exceeds_requested_z_max():
    from vector_asm import propagation_z_grid
    cfg,_=sample_beam()
    cfg['propagation'].update(z_min_nm=350.,z_max_nm=549.,z_step_nm=100.)
    np.testing.assert_allclose(propagation_z_grid(cfg),np.array([350.,450.])*1e-9)


def test_hankel_phase_range_includes_requested_validation_planes():
    from vector_hankel import HankelASM
    cfg,data=sample_beam()
    cfg['propagation'].update(z_max_nm=550.)
    cfg['validation']['observation_z_nm']=[450.,650.,850.]
    asm=HankelASM(data,cfg)
    E,H=asm.propagate(550e-9,np.array([0.,1e-7]))
    assert np.isfinite(E).all() and np.isfinite(H).all()
