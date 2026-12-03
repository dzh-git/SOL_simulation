"""Binary radial geometry; zero cells never remove any substrate."""
from pathlib import Path
import csv
import numpy as np


def parse_pattern(pattern, width_m):
    if not isinstance(pattern, str) or not pattern or set(pattern) - {'0', '1'}:
        raise ValueError('binary_pattern must be a nonempty string containing only 0 and 1')
    if not np.isfinite(width_m) or width_m <= 0:
        raise ValueError('cell width must be finite and positive')
    rings, start, previous_end = [], None, 0
    for idx, bit in enumerate(pattern + '0'):
        if bit == '1' and start is None:
            start = idx
        elif bit == '0' and start is not None:
            rings.append(dict(index=len(rings), start_cell=start, end_cell=idx,
                              inner_radius_m=start * width_m, outer_radius_m=idx * width_m,
                              width_m=(idx-start)*width_m, gap_before_m=(start-previous_end)*width_m))
            previous_end, start = idx, None
    return rings


def export_geometry(cfg, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge, Rectangle
    out = Path(out)
    figdir = out / 'figures'
    figdir.mkdir(parents=True, exist_ok=True)
    g = cfg['geometry']
    rings = parse_pattern(g['binary_pattern'], g['cell_width_nm'] * 1e-9)
    columns = ['index', 'start_cell', 'end_cell', 'inner_radius_m', 'outer_radius_m', 'width_m', 'gap_before_m']
    with (out/'geometry.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rings)
    R = len(g['binary_pattern']) * g['cell_width_nm'] / 1000
    fig, ax = plt.subplots(figsize=(5,5))
    for ring in rings:
        ax.add_patch(Wedge((0,0), ring['outer_radius_m']*1e6, 0, 360,
                          width=ring['width_m']*1e6, facecolor='royalblue', edgecolor='white'))
    ax.set(xlim=(-R*1.1,R*1.1), ylim=(-R*1.1,R*1.1), xlabel='x (um)', ylabel='y (um)', title=f"SOL test pattern {g['binary_pattern']}", aspect='equal')
    fig.tight_layout(); fig.savefig(figdir/'geometry_top.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,3))
    ax.add_patch(Rectangle((0,-g['substrate_thickness_nm']/1000), g['substrate_radius_nm']/1000, g['substrate_thickness_nm']/1000, facecolor='lightgray'))
    for ring in rings:
        ax.add_patch(Rectangle((ring['inner_radius_m']*1e6,0),ring['width_m']*1e6,g['ring_height_nm']/1000,facecolor='royalblue'))
    ax.set(xlim=(0,g['substrate_radius_nm']/1000*1.05),ylim=(-g['substrate_thickness_nm']/1000*1.2,max(g['ring_height_nm']*2,cfg['simulation']['extraction_z_nm']*1.2)/1000),xlabel='r (um)',ylabel='z (um)',title='Finite substrate; exit surface z=0')
    ax.axhline(cfg['simulation']['extraction_z_nm']/1000, linestyle='--', color='red', label='extraction')
    ax.legend(); fig.tight_layout(); fig.savefig(figdir/'geometry_rz.png',dpi=160); plt.close(fig)
    return rings
