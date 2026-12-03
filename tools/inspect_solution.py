from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from configuration import load_config
from check_environment import start_client
import jpype
cfg=load_config('config.json')
client=start_client(cfg)
model=client.load(Path(sys.argv[1]).resolve())
j=model.java
print('sol',model.solutions(), 'data',model.datasets(),flush=True)
for tag in j.result().dataset().tags():
    print('dataset',tag,j.result().dataset(tag).getType(),flush=True)
node=j.result().numerical().create('inspect','Interp')
node.set('expr',['r','z','ewfd.Er','ewfd.Ephi','ewfd.Ez','ewfd.Hr','ewfd.Hphi','ewfd.Hz','ewfd.relEr','ewfd.Ebr'])
node.set('data','dset1'); node.set('edim','2'); node.set('ext',0.); node.selection().all()
node.setInterpolationCoordinates(jpype.JArray(jpype.JDouble,2)([[1e-12,1e-8,5e-7,1e-6,2.8e-6],[3e-7]*5]))
real=np.array(node.getData()); imag=np.array(node.getImagData())
print('shape',real.shape,imag.shape,'real',real,'imag',imag,flush=True)
print('global norm',[(str(v),str(j.sol(v).getSize())) for v in j.sol().tags()],flush=True)
from nearfield_export import interpolate
values=interpolate(model,np.linspace(1e-12,2.85e-6,191),3e-7)
print('PRODUCTION_INTERPOLATION',values.shape,np.isfinite(values).all(),flush=True)
