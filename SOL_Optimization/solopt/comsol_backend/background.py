"""Analytic interface references; these arrays are never labeled solver data."""
import numpy as np
from scipy.constants import physical_constants

Z0 = physical_constants['characteristic impedance of vacuum'][0]


def interface_fields(z_m, cfg, polarization='TM'):
    """Native2D axes are (radial, vertical, negative tangential)."""
    p = cfg['physics']
    na, ng = p['incident_n'], complex(p['substrate_n'], -p['substrate_kappa'])
    k0 = 2*np.pi/(p['wavelength_nm']*1e-9)
    r, t = (na-ng)/(na+ng), 2*na/(na+ng)
    z = np.asarray(z_m)
    f = np.where(z >= 0, np.exp(1j*k0*na*z)+r*np.exp(-1j*k0*na*z),
                 t*np.exp(1j*k0*ng*z))*p['amplitude_V_per_m']
    h = np.where(z >= 0, na*(np.exp(1j*k0*na*z)-r*np.exp(-1j*k0*na*z)),
                 ng*t*np.exp(1j*k0*ng*z))*p['amplitude_V_per_m']/Z0
    E, H = np.zeros((3, *z.shape), complex), np.zeros((3, *z.shape), complex)
    if polarization == 'TM':
        E[0], H[2] = f, h
    elif polarization == 'TE':
        E[2], H[0] = -f, h
    else:
        raise ValueError('Use TE or TM')
    return E, H


def native_to_cylindrical(field):
    """A proper rotation: native(x,y,z) -> physical(r,z,-phi)."""
    return np.array([field[0], -field[2], field[1]])


def uniform_transmitted(depth_m, cfg, raised_height_m=0.):
    p = cfg['physics']
    ng, na = complex(p['substrate_n'], -p['substrate_kappa']), p['incident_n']
    k0 = 2*np.pi/(p['wavelength_nm']*1e-9)
    value = (2*na/(na+ng)*p['amplitude_V_per_m'] *
             np.exp(-1j*k0*(ng*np.asarray(depth_m)+(ng-na)*raised_height_m)))
    E, H = np.zeros((3, *np.shape(value)), complex), np.zeros((3, *np.shape(value)), complex)
    E[0], H[1] = value, -ng*value/Z0
    return E, H


def background_expressions(dimension, polarization='TM'):
    coordinate = 'y' if dimension == 2 else 'z'
    value = f'E0*if({coordinate}>=0,exp(i*k0*na*{coordinate})+rr*exp(-i*k0*na*{coordinate}),tt*exp(i*k0*ng*{coordinate}))'
    return [value, '0', '0'] if dimension == 3 or polarization == 'TM' else ['0', '0', f'-({value})']
