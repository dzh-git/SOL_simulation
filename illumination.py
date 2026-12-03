"""Exact finite beam, exp(+i wt), modal exp(-i m phi), q=(kt,0,+kz).

Angular spectrum: A(kt) (I-khat khat) xhat. Azimuth is integrated
analytically using J0,J1,J2; radial integral uses Gauss-Legendre quadrature.
No paraxial assumption; finite propagating spectrum excludes evanescent input.
"""
import numpy as np
from scipy.special import jv
from scipy.constants import c, mu_0

Z0 = mu_0*c
MODES = np.array([1, -1])


def beam_quadrature(cfg):
    i, mat = cfg['illumination'], cfg['materials']
    k = 2*np.pi*mat['incident_n']/(i['wavelength_nm']*1e-9)
    w = i['waist_radius_nm']*1e-9
    qmax = min(2*np.sqrt(-np.log(i['spectrum_tail_amplitude']))/w, k*i['max_sin_theta'])
    x, wgt = np.polynomial.legendre.leggauss(i['quadrature_order'])
    q = (x+1)*qmax/2
    a, b = q/k, np.sqrt(1-(q/k)**2)
    weights = wgt*qmax/2*q*np.exp(-(w*q/2)**2)
    weights *= i['amplitude_V_per_m']/np.sum(weights*(1-a*a/2))
    return q, a, b, weights, k


def beam_modes(r, z, cfg):
    r = np.asarray(r)
    z = np.broadcast_to(z, r.shape)
    q, a, b, weights, k = beam_quadrature(cfg)
    u = q[:,None]*r.ravel()[None,:]
    J0, J1, J2 = (jv(order, u) for order in (0,1,2))
    phase = weights[:,None]*np.exp(-1j*k*b[:,None]*(z.ravel()[None,:]-cfg['illumination']['waist_z_nm']*1e-9))
    def integ(v):
        return np.sum(phase*v,axis=0).reshape(r.shape)
    R = integ((1-a[:,None]**2/2)*J0+a[:,None]**2/2*J2)
    P = integ((1-a[:,None]**2/2)*J0-a[:,None]**2/2*J2)
    L = integ(1j*a[:,None]*b[:,None]*J1)
    B = integ(b[:,None]*J0)/(Z0/cfg['materials']['incident_n'])
    C = integ(a[:,None]*J1)/(Z0/cfg['materials']['incident_n'])
    E = np.array([[R/2, -1j*m*P/2, L/2] for m in MODES])
    H = np.array([[1j*m*B/2, B/2, -m*C/2] for m in MODES])
    if cfg['illumination']['polarization'] == 'y':
        rotation = np.exp(1j*MODES*np.pi/2).reshape((2,)+(1,)*(E.ndim-1))
        E, H = E*rotation, H*rotation
    return E, H


def comsol_background_expressions(cfg):
    """Differentiable analytic Bessel sums, same quadrature as beam_modes."""
    q, a, b, weights, k = beam_quadrature(cfg)
    radial, phi, axial = [], [], []
    waist = cfg['illumination']['waist_z_nm']*1e-9
    for qj, aj, bj, wj in zip(q, a, b, weights):
        phase = f'({wj:.17g}[V/m]*exp(-i*{k*bj:.17g}[1/m]*(z-({waist:.17g}[m]))))'
        j0, j1, j2 = (f'besselj({l},{qj:.17g}[1/m]*r)' for l in (0,1,2))
        radial.append(f'{phase}*(({1-aj*aj/2:.17g})*{j0}+({aj*aj/2:.17g})*{j2})/2')
        phi.append(f'-i*mode_m*{phase}*(({1-aj*aj/2:.17g})*{j0}-({aj*aj/2:.17g})*{j2})/2')
        axial.append(f'i*{aj*bj:.17g}*{phase}*{j1}/2')
    rotation = 'exp(i*mode_m*pi/2)' if cfg['illumination']['polarization'] == 'y' else '1'
    return [f'({rotation})*('+ '+'.join(items)+')' for items in (radial,phi,axial)]


def outgoing_kz(k, kt):
    root = np.sqrt(np.asarray(k*k-kt*kt,dtype=complex))
    # passive exp(+i wt): forward kz positive real, negative imaginary.
    return np.where(np.imag(root)>0, -root, root)


def slab_coefficients(kt, wavelength, n0, ns, n2, thickness, polarization='s'):
    """Tangential electric-field r,t from z=-d to z=0, all slab reflections.

    Complex indices use n-i*kappa. For p, admittance is n^2/kz;
    for s it is kz. Power T = Re(Y2)/Re(Y0) |t|^2.
    """
    k0=2*np.pi/wavelength
    kz0,kzs,kz2=(outgoing_kz(k0*n,kt) for n in (n0,ns,n2))
    if polarization == 's':
        Y0,Ys,Y2 = kz0,kzs,kz2
    elif polarization == 'p':
        Y0,Ys,Y2 = n0*n0/kz0,ns*ns/kzs,n2*n2/kz2
    else:
        raise ValueError('polarization must be s or p')
    r01,r12=(Y0-Ys)/(Y0+Ys),(Ys-Y2)/(Ys+Y2)
    t01,t12=2*Y0/(Y0+Ys),2*Ys/(Ys+Y2)
    phase=np.exp(-1j*kzs*thickness)
    den=1+r01*r12*phase*phase
    return (r01+r12*phase*phase)/den,t01*t12*phase/den


def slab_transmitted_modes(r,z,cfg):
    """Infinite finite-thickness slab reference for the SAME finite beam.

    Equal, real embedding media; TE/TM transmission is applied to every
    incident plane wave. Finite substrate edges are absent in this reference.
    """
    r=np.asarray(r); q,a,b,weights,k=beam_quadrature(cfg)
    g,i,mat=(cfg[key] for key in ('geometry','illumination','materials'))
    n=mat['incident_n']; ns=complex(mat['substrate_n'],-mat['substrate_k'])
    thick=g['substrate_thickness_nm']*1e-9
    _,ts=slab_coefficients(q,i['wavelength_nm']*1e-9,n,ns,n,thick,'s')
    _,tp=slab_coefficients(q,i['wavelength_nm']*1e-9,n,ns,n,thick,'p')
    # Incident phase from its waist to front face, then slab t, then exit air.
    phase=weights[:,None]*np.exp(-1j*k*b[:,None]*(z-thick-i['waist_z_nm']*1e-9))
    J0,J1,J2=(jv(order,q[:,None]*r.ravel()[None,:]) for order in (0,1,2))
    def integ(v): return np.sum(phase*v,axis=0).reshape(r.shape)
    A=(ts+b*b*tp)[:,None]/2; D=(ts-b*b*tp)[:,None]/2
    R=integ(A*J0+D*J2); P=integ(A*J0-D*J2)
    L=integ(1j*(a*b*tp)[:,None]*J1)
    Br=integ((b*(ts+tp)/2)[:,None]*J0+(b*(tp-ts)/2)[:,None]*J2)/(Z0/n)
    Bp=integ((b*(ts+tp)/2)[:,None]*J0+(b*(ts-tp)/2)[:,None]*J2)/(Z0/n)
    C=integ((a*ts)[:,None]*J1)/(Z0/n)
    E=np.array([[R/2,-1j*m*P/2,L/2] for m in MODES])
    H=np.array([[1j*m*Br/2,Bp/2,-m*C/2] for m in MODES])
    if i['polarization']=='y':
        rotation=np.exp(1j*MODES*np.pi/2).reshape((2,)+(1,)*(E.ndim-1))
        E,H=E*rotation,H*rotation
    return E,H
