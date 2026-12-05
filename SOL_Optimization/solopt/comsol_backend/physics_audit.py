"""Read-only inspection of the evaluated physics in an original saved MPH."""
import numpy as np
from .diagnostics import expression_values


def audit_physics(model,cfg,stats):
    c=model.java.component('comp1');dim=stats['dimension']
    # Points lie strictly inside known material slabs, not on interfaces.
    heights=np.array([-200.,-100.,-1.,1.,75.,149.,151.,275.,399.])*1e-9
    heights=heights[(heights>stats['bottom_m'])&(heights<stats['top_m'])]
    coordinates=np.zeros((dim,len(heights)));coordinates[-1]=heights
    result={'source':'Evaluated original COMSOL solution; no changes/no solve',
            'physical_z_m':heights.tolist(),'expressions':{},'materials':{},'datasets':{},'solutions':{}}
    for expr in ('ewfd.epsilonrxx','ewfd.epsilonryy','ewfd.epsilonrzz','ewfd.k0','freq',
                 'ewfd.Ex','ewfd.Ey','ewfd.Ez','ewfd.Ebx','ewfd.Eby','ewfd.Ebz',
                 'ewfd.relEx','ewfd.relEy','ewfd.relEz','ewfd.Hx','ewfd.Hy','ewfd.Hz',
                 'd(ewfd.Ex,z)' if dim==3 else 'd(ewfd.Ex,y)', 'na','ng','k0','dom'):
        try:
            values=expression_values(model,coordinates,expr)
            result['expressions'][expr]={'real':values.real.tolist(),'imag':values.imag.tolist()}
        except Exception as exc:result['expressions'][expr]={'unavailable':str(exc)[-800:]}
    for tag in c.material().tags():
        material=c.material(str(tag));properties={}
        for name in ('relpermittivity','relpermeability','electricconductivity'):
            try:properties[name]=list(map(str,material.propertyGroup('def').getStringArray(name)))
            except Exception as exc:properties[name]={'unavailable':str(exc)[:200]}
        result['materials'][str(tag)]={'selection_entities':list(map(int,material.selection().entities())),
            'properties':properties}
    for tag in model.java.result().dataset().tags():
        node=model.java.result().dataset(str(tag));properties={}
        for name in list(node.properties()):
            try:properties[str(name)]=str(node.getString(str(name)))
            except Exception:pass
        result['datasets'][str(tag)]={'type':str(node.getType()),'properties':properties}
    for tag in model.java.sol().tags():
        node=model.java.sol(str(tag))
        result['solutions'][str(tag)]={'size':list(map(int,node.getSize())),'features':list(map(str,node.feature().tags()))}
    result['physics_domains']=list(map(int,c.physics('ewfd').selection().entities()))
    return result
