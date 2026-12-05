import importlib
import numpy as np
from scipy.constants import c, mu_0


def test_forward_oblique_wave_transversality_phase_and_H():
    assert importlib.util.find_spec('vector_asm') is not None
    from vector_asm import VectorASM
    N, dx, wavelength = 32, 60e-9, 633e-9
    qx = 2*np.pi/(N*dx)
    k = 2*np.pi/wavelength
    kz = np.sqrt(k*k-qx*qx)
    x=(np.arange(N)-N//2)*dx
    E=np.zeros((3,N,N),complex)
    E[0]=np.exp(-1j*qx*x)[None,:]
    E[2]=-qx/kz*E[0]
    H=np.zeros_like(E); H[1]=k*k/kz/(2*np.pi*c/wavelength*mu_0)*E[0]
    asm=VectorASM(E,H,dx,wavelength,1.)
    ep,hp=asm.propagate(450e-9)
    np.testing.assert_allclose(ep,E*np.exp(-1j*kz*450e-9),atol=1e-10)
    np.testing.assert_allclose(hp,H*np.exp(-1j*kz*450e-9),atol=1e-12)


def test_backward_wave_and_evanescent_decay():
    assert importlib.util.find_spec('vector_asm') is not None
    from vector_asm import VectorASM
    from illumination import Z0
    N=32; dx=40e-9; wavelength=633e-9; k=2*np.pi/wavelength
    E=np.zeros((3,N,N),complex); E[0]=1
    H=np.zeros_like(E); H[1]=-1/Z0
    asm=VectorASM(E,H,dx,wavelength,1.)
    ef,_=asm.propagate(100e-9,directions='forward')
    eb,_=asm.propagate(100e-9,directions='both')
    assert np.max(np.abs(ef))<1e-12
    np.testing.assert_allclose(eb,E*np.exp(1j*k*100e-9),atol=1e-12)
    qx=2*np.pi*3/(N*dx); kz=-1j*np.sqrt(qx*qx-k*k)
    x=(np.arange(N)-N//2)*dx
    E[:]=0; H[:]=0
    E[1]=np.exp(-1j*qx*x)[None,:]
    H[0]=-kz/(2*np.pi*c/wavelength*mu_0)*E[1]
    H[2]=qx/(2*np.pi*c/wavelength*mu_0)*E[1]
    asm=VectorASM(E,H,dx,wavelength,1.)
    ep,_=asm.propagate(100e-9)
    np.testing.assert_allclose(ep,E*np.exp(-1j*kz*100e-9),atol=1e-10)


def test_modal_reconstruction_axis_is_cartesian_linear_polarization():
    assert importlib.util.find_spec('vector_asm') is not None
    from vector_asm import reconstruct
    from illumination import beam_modes
    from configuration import load_config
    cfg=load_config('config.json')
    r=np.linspace(0,3e-6,401)
    z=cfg['illumination']['waist_z_nm']*1e-9
    E,H=beam_modes(r,z,cfg)
    data=dict(r_m=r,E=E,H=H,modes=np.array([1,-1]))
    axis=np.arange(-2,3)*1e-8
    ec,hc=reconstruct(data,axis,axis)
    np.testing.assert_allclose(ec[:,2,2],[1,0,0],atol=1e-12)
    assert np.max(np.abs(ec[1]))<0.001
    assert np.all(np.isfinite(hc))


def test_fft_rejects_unsafe_padding_before_allocation():
    import pytest
    from vector_asm import VectorASM
    E=np.zeros((3,32,32),complex); H=np.zeros_like(E)
    with pytest.raises(MemoryError,match='FFT'):
        VectorASM(E,H,20e-9,405e-9,padding=4096)
