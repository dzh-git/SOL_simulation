"""Compare extraction and COMSOL quadrature on saved real solutions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
from configuration import load_config,write_json
from check_environment import start_client
from nearfield_export import interpolate
from comsol_builder import dimensions
from vector_asm import modal_power
from jpype import JInt
cfg=load_config(Path(sys.argv[1])/'config_snapshot.json')
client=start_client(cfg); d=dimensions(cfg)
results=[]
for m in (1,-1):
    model=client.load(Path(sys.argv[1])/f'SOL_m{m:+d}.mph'); c=model.java.component('comp1')
    gm,sim=cfg['geometry'],cfg['simulation']
    fr=(gm['substrate_radius_nm']+sim['radial_air_extension_nm']/2)*1e-9
    fb=-(gm['substrate_thickness_nm']+sim['input_air_nm']/2)*1e-9
    ft=(gm['ring_height_nm']+sim['output_air_nm'])/2*1e-9
    rr=np.linspace(1e-12,fr,1001); zz=np.linspace(fb,ft,1001)
    t=interpolate(model,rr,ft); b=interpolate(model,rr,fb); side=interpolate(model,fr,zz)
    pt=modal_power(rr,t[None,:3],t[None,3:]); pb=modal_power(rr,b[None,:3],b[None,3:])
    ps=float(np.pi*fr*np.trapz(np.real(side[1]*side[5].conj()-side[2]*side[4].conj()),zz))
    results.append(dict(m=m,selection='homogeneous_air_midpoint_box',radius_m=fr,bottom_z_m=fb,top_z_m=ft,top=pt,bottom=pb,side=ps,balance=pt-pb+ps))
    for epsilon in [1e-12,1e-9,1e-8,4e-8]:
        r=np.linspace(1e-12,d['R']-epsilon,1001); z=np.linspace(d['bottom']+epsilon,d['top']-epsilon,1001)
        for selection in [None,'physical_domains']:
            top=interpolate(model,r,d['top']-epsilon,selection=selection)
            bot=interpolate(model,r,d['bottom']+epsilon,selection=selection)
            side=interpolate(model,d['R']-epsilon,z,selection=selection)
            sr=np.real(side[1]*side[5].conj()-side[2]*side[4].conj())
            pt=modal_power(r,top[None,:3],top[None,3:]); pb=modal_power(r,bot[None,:3],bot[None,3:])
            ps=float(np.pi*(d['R']-epsilon)*np.trapz(sr,z))
            results.append(dict(m=m,epsilon=epsilon,selection=selection,top=pt,bottom=pb,side=ps,balance=pt-pb+ps))
            write_json(Path(sys.argv[1])/'flux_diagnosis.json',results)
    for tag,coord,value,expr in [('flux_top','z',d['top'],'ewfd.Poavz'),('flux_bottom','z',d['bottom'],'-ewfd.Poavz'),('flux_side','r',d['R'],'ewfd.Poavr')]:
        c.selection().create(tag,'Box'); sel=c.selection(tag)
        sel.set('entitydim',JInt(1)); sel.set('condition','inside')
        sel.set('xmin',-1e-12); sel.set('xmax',d['R']+1e-12)
        sel.set('ymin',d['bottom']-1e-12); sel.set('ymax',d['top']+1e-12)
        coord='x' if coord=='r' else 'y'
        sel.set(coord+'min',value-1e-12); sel.set(coord+'max',value+1e-12)
        node=model.java.result().numerical().create(tag,'IntLine'); node.selection().named(tag)
        node.set('expr',expr); node.set('data','dset1'); node.set('intsurface','on')
        results.append(dict(m=m,selection=tag,entities=[int(v) for v in sel.entities()],integral=float(np.array(node.getReal()).sum())))
    client.remove(model)
write_json(Path(sys.argv[1])/'flux_diagnosis.json',results)
print(json.dumps(results,indent=2))
