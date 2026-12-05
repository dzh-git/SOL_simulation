"""Local TE/TM field reconstruction and exact incremental cached propagation.

The propagation and cache algebra are linear; the local-plane structural
approximation is not exact. Its periodic seam/curvature errors are measured
against real3D fields before production optimization can be enabled.
"""
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import numpy as np
import psutil
from ..configuration import response_signature, target_signature, geometry_signature, validation_signature, signature
from ..geometry.coding import cell_count, pattern_indices, windows
from ..errors import MissingResponses
from ..response_database.store import require_gate
from ..comsol_backend.background import uniform_transmitted, interface_fields, native_to_cylindrical, Z0
from ..propagation.periodic import PeriodicPropagator
from ..objectives.power import disk_powers, periodic_plane_power


class ContributionCache:
    def __init__(self, directory, signature_value, max_mb):
        self.directory = Path(directory)/signature_value
        self.directory.mkdir(parents=True, exist_ok=True)
        self.memory = OrderedDict()
        self.bytes, self.limit = 0, max_mb*1024**2

    def get(self, index, code, calculate):
        key = f'{index}_{code}'
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        path = self.directory/(key+'.npz')
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                value = archive['E'], archive['H']
        else:
            value = calculate()
            temporary = path.with_suffix('.npz.writing')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, E=value[0], H=value[1])
            temporary.replace(path)
        size = sum(array.nbytes for array in value)
        if size <= self.limit:
            while self.memory and self.bytes+size > self.limit:
                _, old = self.memory.popitem(last=False)
                self.bytes -= sum(array.nbytes for array in old)
            self.memory[key] = value
            self.bytes += size
        return value


class LocalForwardModel:
    def __init__(self, cfg, store, cache_directory, research=False, gate_path=None):
        self.cfg, self.store, self.research = cfg, store, research
        self.response_version = store.version
        if not research:
            if store.origin != 'COMSOL':
                raise ValueError('Formal evaluation requires real COMSOL responses')
            require_gate(gate_path or Path(store.directory)/'validation_gate.json', response_signature(cfg), geometry_signature(cfg),
                         validation_contract=validation_signature(cfg), response_store=store)
        if store.signature != response_signature(cfg):
            raise ValueError('Response/configuration signature mismatch')
        self.period = cfg['geometry']['period_um']*1e-6
        self.dr = cfg['geometry']['cell_width_nm']*1e-9
        self.half_width = cfg['database']['half_width']
        self.count = cell_count(self.period, self.dr)
        n = 2*int(np.ceil(self.period/(2*cfg['propagation']['source_step_nm']*1e-9)))
        from ..resources import check_field_budget
        check_field_budget(cfg,(n,n),(cfg['propagation']['target_grid_size'],)*2)
        self.source_axis = (np.arange(n)+.5)*self.period/n-self.period/2
        xx, yy = np.meshgrid(self.source_axis, self.source_axis, indexing='xy')
        self.radius, self.phi = np.hypot(xx, yy), np.arctan2(yy, xx)
        self.indices = pattern_indices(xx, yy, self.period, self.dr)
        self.centers = tuple(map(int, np.unique(self.indices)))
        ordering = np.argsort(self.indices.ravel(), kind='stable')
        counts = np.bincount(self.indices.ravel(), minlength=self.count)
        starts = np.cumsum(np.r_[0, counts])
        self.positions = {i: ordering[starts[i]:starts[i+1]] for i in self.centers}
        self.shape = (3, n, n)
        self.bg_E, self.bg_H = uniform_transmitted(cfg['comsol']['extraction_depth_nm']*1e-9, cfg)
        upper_z = (cfg['geometry']['ring_height_nm']+cfg['comsol']['air_height_nm']/2)*1e-9
        ue, uh = interface_fields(np.asarray(upper_z), cfg, 'TM')
        self.bg_upper_E, self.bg_upper_H = native_to_cylindrical(ue), native_to_cylindrical(uh)
        self.index = complex(cfg['physics']['substrate_n'], -cfg['physics']['substrate_kappa'])
        self.wavelength = cfg['physics']['wavelength_nm']*1e-9
        self.depth = cfg['target']['focal_depth_um']*1e-6-cfg['comsol']['extraction_depth_nm']*1e-9
        if self.depth < 0:
            raise ValueError('Target lies upstream of the near-field extraction plane')
        size = cfg['propagation']['target_grid_size']
        half = cfg['propagation']['target_half_width_nm']*1e-9
        self.target_axis = (np.arange(size)+.5)*2*half/size-half
        self.pin = cfg['physics']['amplitude_V_per_m']**2*cfg['physics']['incident_n']/(2*Z0)*self.period**2
        self.cache = ContributionCache(cache_directory, signature({'response_version': store.version,
                                       'target_signature': target_signature(cfg)}),
                                       cfg['propagation']['contribution_cache_mb'])
        self.current_pattern, self.current_E, self.current_H = None, None, None
        self.evaluations, self.full_recalculations = 0, 0
        self.diagnostics = {}
        self.audited_pattern, self.latest_audit = None, None

    @lru_cache(maxsize=512)
    def response(self, code):
        return self.store.get(code)

    def _check_pattern(self, pattern):
        if self.store.version != self.response_version:
            raise ValueError('Database version changed; create a fresh forward model and reevaluate candidates')
        if len(pattern) != self.count or set(pattern)-{'0', '1'}:
            raise ValueError('Pattern has incorrect square radial coverage')
        codes = windows(pattern, self.half_width)
        missing = self.store.missing(codes[i] for i in self.centers)
        if missing:
            raise MissingResponses(missing)
        return codes

    def _region(self, index, code, plane='lower'):
        mask = self.positions[index]
        record = self.response(code)
        offset = self.radius.ravel()[mask]-(index+.5)*self.dr
        cosine, sine = np.cos(self.phi.ravel()[mask]), np.sin(self.phi.ravel()[mask])
        def sample(key):
            return np.array([np.interp(offset, record['offset_m'], component)
                             for component in record[key]])
        prefix = 'upper_' if plane == 'upper' else ''
        ete, hte, etm, htm = (sample(prefix+key) for key in ('E_TE', 'H_TE', 'E_TM', 'H_TM'))
        # Local radial TM and tangential TE incidences coherently reconstruct x.
        er, ep, ez = cosine*etm[0], -sine*ete[1], cosine*etm[2]
        hr, hp, hz = -sine*hte[0], cosine*htm[1], -sine*hte[2]
        e = np.array([er*cosine-ep*sine, er*sine+ep*cosine, ez])
        h = np.array([hr*cosine-hp*sine, hr*sine+hp*cosine, hz])
        bg_e, bg_h = ((self.bg_upper_E, self.bg_upper_H) if plane == 'upper' else (self.bg_E, self.bg_H))
        return mask, e-bg_e[:, None], h-bg_h[:, None]

    def reconstruct(self, pattern, plane='lower'):
        codes = self._check_pattern(pattern)
        bg_e, bg_h = ((self.bg_upper_E, self.bg_upper_H) if plane == 'upper' else (self.bg_E, self.bg_H))
        e = np.broadcast_to(bg_e[:, None, None], self.shape).copy()
        h = np.broadcast_to(bg_h[:, None, None], self.shape).copy()
        for index in self.centers:
            mask, de, dh = self._region(index, codes[index], plane)
            e.reshape(3, -1)[:, mask] += de
            h.reshape(3, -1)[:, mask] += dh
        return e, h

    def propagate(self, e, h):
        operator = PeriodicPropagator(e, h, self.period, self.wavelength, self.index)
        et, ht = operator.fields(self.depth, self.target_axis, self.target_axis)
        return et, ht, operator.diagnostics

    def full_fields(self, pattern):
        e, h = self.reconstruct(pattern)
        et, ht, diagnostics = self.propagate(e, h)
        codes = windows(pattern, self.half_width)
        if all('upper_E_TE' in self.response(codes[i]) for i in self.centers):
            upper_e, upper_h = self.reconstruct(pattern, 'upper')
            bottom = periodic_plane_power(e, h, self.period)
            upper = periodic_plane_power(upper_e, upper_h, self.period)
            lossless = not self.cfg['physics']['substrate_kappa'] and not self.cfg['physics']['ring_kappa']
            residual = bottom-upper if lossless else None
            self.latest_audit = {'status': 'reconstructed_two_plane_periodic_model',
                                 'transmission': bottom/self.pin, 'reflection': 1-upper/self.pin,
                                 'side_flux': {'pair_net_W': [0., 0.], 'individual_faces_W': None,
                                               'source': 'periodic cancellation identity, not independent face reconstruction'},
                                 'absorption': 0. if lossless else None,
                                 'closed_box_balance_W': residual,
                                 'balance_relative': abs(residual)/self.pin if lossless else None,
                                 'note': 'Self-consistency of local reconstruction; not independent full-device COMSOL validation'}
            self.audited_pattern = pattern
        diagnostics = dict(diagnostics, reconstructed_plane_net_W=periodic_plane_power(e, h, self.period),
                           structure_model='local planar approximation; periodic seam/curvature require validation')
        return et, ht, diagnostics

    def _contribution(self, index, code):
        def calculate():
            mask, de, dh = self._region(index, code)
            e, h = np.zeros(self.shape, complex), np.zeros(self.shape, complex)
            e.reshape(3, -1)[:, mask], h.reshape(3, -1)[:, mask] = de, dh
            et, ht, _ = self.propagate(e, h)
            return et, ht
        return self.cache.get(index, code, calculate)

    def evaluate(self, pattern):
        codes = self._check_pattern(pattern)
        self.evaluations += 1
        changed = ([] if self.current_pattern is None else
                   [j for j, (a, b) in enumerate(zip(pattern, self.current_pattern)) if a != b])
        affected = {i for j in changed for i in range(max(0, j-self.half_width),
                                                     min(self.count, j+self.half_width+1))}
        affected.intersection_update(self.centers)
        interval = self.cfg['optimization']['recompute_interval']
        if self.current_pattern is None or len(affected) > len(self.centers)//2 or self.evaluations % interval == 0:
            self.current_E, self.current_H, self.diagnostics = self.full_fields(pattern)
            self.full_recalculations += 1
        elif changed:
            previous = windows(self.current_pattern, self.half_width)
            for index in sorted(affected):
                if previous[index] == codes[index]:
                    continue
                old_e, old_h = self._contribution(index, previous[index])
                new_e, new_h = self._contribution(index, codes[index])
                self.current_E += new_e-old_e
                self.current_H += new_h-old_h
        self.current_pattern = pattern
        radii = [d*.5e-9 for d in self.cfg['target']['disk_diameters_nm']]
        metrics = disk_powers(self.current_E, self.current_H, self.target_axis, self.target_axis, radii, self.pin)
        eta = metrics['eta']
        objective = self.cfg['target']['objective']
        score = eta[1] if objective == 'eta_1000' else eta[0]
        if objective == 'weighted':
            score = sum(a*b for a, b in zip(self.cfg['target']['weights'], eta))
        unavailable = {'status': 'unavailable_for_this_candidate', 'side_flux': None,
                       'absorption': 0. if not self.cfg['physics']['substrate_kappa'] and not self.cfg['physics']['ring_kappa'] else None,
                       'closed_box_balance': None,
                       'note': 'Finalize performs full two-plane audit when response data include both planes'}
        return dict(metrics, score=float(score), evaluable=True,
                    ring_power_W=metrics['powers_W'][1]-metrics['powers_W'][0],
                    valid_focus=None, focal_depth_m=None, fwhm_x_m=None, fwhm_y_m=None,
                    power_audit=self.latest_audit if self.audited_pattern == pattern else unavailable,
                    response_version=self.response_version, target_signature=target_signature(self.cfg))

    def finalize(self, pattern):
        """Force complete recomputation and a current model power audit."""
        self.current_pattern = None
        return self.evaluate(pattern)
