"""HDF5 fields plus SQLite index; original response/model files are retained."""
from pathlib import Path
import hashlib
import json
import sqlite3
import h5py
import numpy as np
from ..configuration import write_json, signature
from ..errors import MissingResponses


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


class ResponseStore:
    def __init__(self, directory, response_signature, origin='COMSOL'):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.origin, self.signature = origin, response_signature
        if origin not in ('COMSOL', 'analytic_test'):
            raise ValueError('Explicit COMSOL or analytic_test origin required')
        meta = self.directory/'database.json'
        if meta.exists():
            actual = json.loads(meta.read_text(encoding='utf-8'))
            if actual['response_signature'] != self.signature or actual['origin'] != origin:
                raise ValueError('Database signature/origin mismatch; use a new directory')
        else:
            write_json(meta, {'response_signature': self.signature, 'origin': origin, 'schema': 1})
        with self.connection() as connection:
            connection.execute('CREATE TABLE IF NOT EXISTS responses '
                               '(code TEXT PRIMARY KEY, file TEXT NOT NULL, sha256 TEXT NOT NULL, metadata TEXT NOT NULL)')

    def connection(self):
        return sqlite3.connect(self.directory/'index.sqlite3')

    @property
    def codes(self):
        with self.connection() as connection:
            return tuple(row[0] for row in connection.execute('SELECT code FROM responses ORDER BY code'))

    @property
    def version(self):
        with self.connection() as connection:
            rows = list(connection.execute('SELECT code,sha256 FROM responses ORDER BY code'))
        return signature({'signature': self.signature, 'rows': rows}) if rows else 'empty'

    def manifest(self):
        """Immutable content identifiers; new codes may be appended separately."""
        with self.connection() as connection:
            return dict(connection.execute('SELECT code,sha256 FROM responses ORDER BY code'))

    def missing(self, codes):
        available = set(self.codes)
        return tuple(sorted(set(codes)-available))

    def put(self, code, data, metadata):
        if not code or set(code)-{'0', '1'} or len(code) % 2 != 1:
            raise ValueError('Response code must have positive odd binary length')
        if metadata.get('source') != self.origin:
            raise ValueError(f'Response requires {self.origin} source provenance')
        metadata = dict(metadata)
        if self.origin == 'COMSOL':
            models = metadata.get('source_models', [])
            if len(models) < 2 or any(not Path(p).is_file() or Path(p).suffix != '.mph' for p in models):
                raise ValueError('COMSOL response needs both original solved model states')
            metadata['model_hashes'] = {str(Path(p).resolve()): file_hash(p) for p in models}
        offset = np.asarray(data['offset_m'], float)
        if offset.ndim != 1 or len(offset) < 2 or not np.all(np.isfinite(offset)) or np.any(np.diff(offset) <= 0):
            raise ValueError('Invalid response sampling')
        for key in ('E_TE', 'H_TE', 'E_TM', 'H_TM'):
            value = np.asarray(data[key])
            if value.shape != (3, len(offset)) or not np.iscomplexobj(value) or not np.all(np.isfinite(value)):
                raise ValueError(f'Invalid full complex response {key}')
        content = signature({'code': code, 'metadata': metadata,
                             'arrays': {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                                        for key, value in data.items()}})
        destination = self.directory/f'{code}_{content[:16]}.h5'
        if not destination.exists():
            temporary = destination.with_suffix('.h5.writing')
            with h5py.File(temporary, 'w') as hdf:
                for key, value in data.items():
                    hdf.create_dataset(key, data=value, compression='gzip', shuffle=True)
                hdf.attrs['metadata_json'] = json.dumps(metadata)
                hdf.attrs['response_signature'] = self.signature
                hdf.attrs['origin'] = self.origin
            temporary.replace(destination)
        digest = file_hash(destination)
        with self.connection() as connection:
            connection.execute('INSERT OR REPLACE INTO responses VALUES (?,?,?,?)',
                               (code, destination.name, digest, json.dumps(metadata)))
        return destination

    def get(self, code):
        with self.connection() as connection:
            row = connection.execute('SELECT file,sha256,metadata FROM responses WHERE code=?', (code,)).fetchone()
        if row is None:
            raise MissingResponses([code])
        path = self.directory/row[0]
        if not path.is_file() or file_hash(path) != row[1]:
            raise ValueError(f'Corrupt response file for {code}')
        with h5py.File(path, 'r') as hdf:
            if hdf.attrs['response_signature'] != self.signature or hdf.attrs['origin'] != self.origin:
                raise ValueError('Response file signature mismatch')
            result = {key: np.asarray(hdf[key]) for key in hdf.keys()}
            result['metadata'] = json.loads(hdf.attrs['metadata_json'])
        return result


def require_gate(path, expected_signature, expected_geometry_signature=None,
                 validation_contract=None, response_store=None):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Validation gate missing; run full validation first')
    gate = json.loads(path.read_text(encoding='utf-8'))
    if gate.get('response_signature') != expected_signature:
        raise ValueError('Validation gate signature mismatch')
    if expected_geometry_signature is not None and gate.get('geometry_signature') != expected_geometry_signature:
        raise ValueError('Validation gate geometry signature mismatch')
    if not gate.get('passed'):
        raise ValueError('Validation gate failed or inconclusive; inspect its findings')
    if validation_contract is None or gate.get('validation_signature') != validation_contract:
        raise ValueError('Validation contract signature missing or mismatched')
    if gate.get('source') != 'COMSOL' or not all(gate.get('checks', {}).get(key, False)
                                               for key in ('background', 'numerical', 'locality', 'reconstruction')):
        raise ValueError('Validation gate lacks actual COMSOL evidence')
    if response_store is None or response_store.origin != 'COMSOL':
        raise ValueError('Validation requires the actual COMSOL response store')
    evidence = gate.get('response_manifest')
    actual = response_store.manifest()
    if not evidence or any(actual.get(code) != digest for code, digest in evidence.items()):
        raise ValueError('Validated response data changed or are missing; repeat validation')
    for code in evidence:
        response_store.get(code)  # checks actual HDF5 checksum, not just index
    return gate
