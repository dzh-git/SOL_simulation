"""Exploratory, real COMSOL API probe (not production simulation)."""
from pathlib import Path
import json
import sys
import mph

out = Path(__file__).resolve().parents[1] / 'results' / 'environment'
out.mkdir(parents=True, exist_ok=True)
if '--server' in sys.argv:
    client = mph.start(cores=2, version='6.4', port=2038)
else:
    mph.option('session', 'stand-alone')
    client = mph.start(cores=2, version='6.4')
print('STARTED', client.version, flush=True)
print('PRODUCTS', client.modules(), flush=True)
model = client.create('EWFD_API_probe')
j = model.java
j.component().create('comp1', True)
c = j.component('comp1')
c.geom().create('geom1', 2)
c.geom('geom1').axisymmetric(True)
g = c.geom('geom1')
g.create('r1', 'Rectangle')
g.feature('r1').set('size', ['1[um]', '2[um]'])
g.feature('r1').set('pos', ['0', '-1[um]'])
g.run()
c.physics().create('ewfd', 'ElectromagneticWavesFrequencyDomain', 'geom1')
p = c.physics('ewfd')

def props(node):
    result = {}
    for key in node.properties():
        key = str(key)
        try:
            value = str(node.getString(key))
        except Exception:
            value = '?'
        try:
            allowed = [str(v) for v in node.getAllowedPropertyValues(key)]
        except Exception:
            allowed = []
        result[key] = {'value': value, 'allowed': allowed}
    return result

dump = {'features': {}}
for tag in p.feature().tags():
    dump['features'][str(tag)] = props(p.feature(tag))
for tag in p.prop().tags():
    dump[str(tag)] = props(p.prop(tag))
c.coordSystem().create('pml1', 'PML')
dump['PML'] = props(c.coordSystem('pml1'))
j.result().numerical().create('interp_probe', 'Interp')
dump['Interp'] = props(j.result().numerical('interp_probe'))
(out / 'ewfd_api.json').write_text(json.dumps(dump, indent=2), encoding='utf-8')
model.save(out / 'probe.mph')
print(json.dumps(dump, indent=2), flush=True)
