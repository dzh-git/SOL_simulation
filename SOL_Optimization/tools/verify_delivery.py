"""Check the immutable delivery archive; no COMSOL installation is needed."""
from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parents[1]
manifest_path = root/'DELIVERY_MANIFEST.json'
if not manifest_path.is_file():
    raise SystemExit('Run this check in the extracted delivery archive.')
manifest = json.loads(manifest_path.read_text(encoding='utf8'))
failures = []
for row in manifest['files']:
    path = (root/row['path']).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        failures.append(row['path']+': missing or outside root')
        continue
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    if path.stat().st_size != row['bytes'] or digest.hexdigest() != row['sha256']:
        failures.append(row['path']+': content changed')
print(json.dumps({'checked_files':len(manifest['files']), 'failures':failures}, ensure_ascii=False))
sys.exit(bool(failures))
