"""Resolve moved source copies without rewriting their historical provenance."""
from pathlib import Path,PureWindowsPath
import json
from .store import file_hash
from ..configuration import signature


def _check_manifest_file(path):
    path=Path(path).resolve()
    for root in path.parents:
        manifest=root/'DELIVERY_MANIFEST.json'
        if not manifest.is_file():
            continue
        rows={row['path']:row for row in json.loads(manifest.read_text(encoding='utf8'))['files']}
        row=rows.get(path.relative_to(root).as_posix())
        if row is None or file_hash(path)!=row['sha256']:
            raise ValueError(f'Relocated source checksum differs from delivery manifest: {path}')
        return
    raise ValueError('Legacy relocated source needs its delivery manifest (DELIVERY_MANIFEST.json) with original export/model checksums')


def resolve_exported_model(export_path,metadata):
    export=Path(export_path).resolve()
    original_text=metadata.get('source_model','')
    historical=Path(original_text)
    name=PureWindowsPath(original_text).name if '\\' in original_text else historical.name
    model=export.parent/name
    if model.suffix != '.mph' or not model.is_file():
        raise ValueError('Paired original solved MPH state missing')
    expected=metadata.get('source_model_sha256')
    if expected:
        if file_hash(model)!=expected:
            raise ValueError('Paired model checksum differs from exported provenance')
    elif historical.resolve()!=model.resolve():
        _check_manifest_file(export);_check_manifest_file(model)
        if (export.parent/'task.json').is_file():
            _check_manifest_file(export.parent/'task.json')
    task_path=export.parent/'task.json'
    if metadata.get('source_task_signature') or metadata.get('source_configuration_signature'):
        if not task_path.is_file():
            raise ValueError('Original signed source task is missing')
        task=json.loads(task_path.read_text(encoding='utf8'))
        if metadata.get('source_task_signature') and signature(task)!=metadata['source_task_signature']:
            raise ValueError('Original source task signature differs from export')
        if metadata.get('source_configuration_signature') and signature(task['config'])!=metadata['source_configuration_signature']:
            raise ValueError('Original source configuration signature differs from export')
    return model
