"""Compact coefficient states are initial guesses only, never fitted sources."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import resample
from .current_space import CurrentSpace
from .grid_memory import sample_material


def physical_identity(cfg,code,nz):
    p=cfg['physics'];g=cfg['geometry']
    return {'physics':p,'geometry':{k:g[k]for k in('period_um','cell_width_nm','ring_height_nm')},
        'pattern':code,'z_cells':nz,'phase_contract':'exp(+iwt),airnormal-x/y,z0,halfspace-v1','material_subpixels':4}


def save_state(path,coefficients,space,cfg,code,nyquist_policy):
    path=Path(path)
    if path.suffix.lower()!='.npz':raise ValueError('State path must explicitly end in .npz')
    if path.exists():raise FileExistsError('Preserve existing coefficient state')
    value=np.asarray(coefficients,complex)
    if value.shape!=(space.size,)or not np.isfinite(value).all():raise ValueError('Finite compact coefficients required')
    material=sample_material(cfg,code,space.n)
    expected=material[:space.width,:space.width]>0 if space.material_only else np.ones_like(space.mask)
    if not np.array_equal(expected,space.mask):raise ValueError('State coordinates differ from configured material')
    meta={'schema':1,'role':'initial_guess_only; not a validated source/reference',
        'identity':physical_identity(cfg,code,space.nz),'n':space.n,'nz':space.nz,'rank':space.rank,
        'material_only':space.material_only,'mirror':space.mirror,'nyquist_policy':nyquist_policy}
    with path.open('xb')as stream:
        np.savez_compressed(stream,coefficients=value,basis=space.basis,material_fraction=material,metadata_json=json.dumps(meta))


def load_initial_state(path,cfg,code,space,nyquist_policy):
    with np.load(path,allow_pickle=False)as f:
        meta=json.loads(str(f['metadata_json']));basis=f['basis'];material=f['material_fraction'];value=f['coefficients']
    if meta.get('schema')!=1 or meta['identity']!=physical_identity(cfg,code,space.nz):
        raise ValueError('Saved initial-state physics/geometry identity differs')
    if meta['nyquist_policy']!=nyquist_policy or meta['mirror']!=space.mirror or meta['material_only']!=space.material_only:
        raise ValueError('Initial-state coordinate policy differs')
    if basis.shape!=space.basis.shape or not np.allclose(basis,space.basis,rtol=0,atol=2e-12):raise ValueError('Initial-state basis differs')
    expected=sample_material(cfg,code,meta['n'])
    if material.shape!=expected.shape or not np.array_equal(material,expected):raise ValueError('Saved material differs from physics identity')
    old=CurrentSpace(material,meta['nz'],material_only=meta['material_only'],mirror=meta['mirror'],basis_size=meta['rank'],
        polarization_axis=cfg['physics']['polarization'])
    if value.shape!=(old.size,)or not np.isfinite(value).all():raise ValueError('Invalid saved initial coefficients')
    coeff=old.expand_coefficients(value)
    if old.n!=space.n:
        coeff=resample(resample(coeff,space.n,axis=-1),space.n,axis=-2)
        # resample keeps the original index-zero location. Shift to the new
        # physical first-cell center, including the split even Nyquist mode.
        f=np.fft.fftfreq(space.n)*space.n;shift=1/(2*space.n)-1/(2*old.n)
        phase=np.exp(2j*np.pi*shift*(f[:,None]+f[None,:]))
        coeff=np.fft.ifft2(np.fft.fft2(coeff,axes=(-2,-1))*phase,axes=(-2,-1))
    return space.restrict_coefficients(coeff)
