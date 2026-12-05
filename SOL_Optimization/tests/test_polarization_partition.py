import numpy as np
import pytest
from solopt.coupling.rcwa1d import RCWA1D
from solopt.coupling import polarization


@pytest.mark.parametrize('pol',['TE','TM'])
@pytest.mark.parametrize('pattern',['010','111'])
def test_partition_sources_rebuild_the_full_rcwa_scattered_field(pol,pattern):
    solver=RCWA1D(period_m=600e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.544217266837,relief_index=2.544217266837,
        cell_width_m=100e-9,pattern=pattern,polarization=pol,harmonics=41)
    x=np.linspace(-250e-9,250e-9,17);z=-100e-9
    left=polarization.partition_radiation(solver,(-300e-9,0.),x,z,64)
    right=polarization.partition_radiation(solver,(0.,300e-9),x,z,64)
    total=solver.fields(x,z)[0]
    background=np.zeros_like(total)
    background[1 if pol=='TE' else 0]=(2*solver.na/(solver.na+solver.ng)*solver.amplitude*
        np.exp(1j*solver.k0*solver.ng*z))
    np.testing.assert_allclose(left+right,total-background,atol=2e-10,rtol=2e-10)


def test_zero_relief_current_gives_zero_radiation():
    solver=RCWA1D(period_m=600e-9,wavelength_m=405e-9,height_m=150e-9,
        incident_index=1.,substrate_index=2.,relief_index=2.,cell_width_m=100e-9,
        pattern='000',polarization='TM',harmonics=21)
    v=polarization.partition_radiation(solver,(-300e-9,300e-9),np.array([0.]),-100e-9,32)
    np.testing.assert_allclose(v,0.,atol=1e-13)
