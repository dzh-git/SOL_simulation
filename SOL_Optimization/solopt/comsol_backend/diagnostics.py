"""Explicit vertical PML A/B setup and read-only generated-coordinate audit."""
import numpy as np


def vertical_pml_spec(bottom,top,thickness,dimension):
    if dimension not in (2,3) or not all(np.isfinite(v) for v in (bottom,top,thickness)) or bottom>=top or thickness<=0:
        raise ValueError('Valid physical box and positive PML thickness required')
    axis='z' if dimension==3 else 'y'
    return [{'tag':'pmltop_explicit','selection':'geom1_pmltop_dom','directions':1,'axis':axis,
             'distance':f'{axis}-({top:.17g}[m])','thickness_m':thickness,'distance_at':lambda v:v-top},
            {'tag':'pmlbottom_explicit','selection':'geom1_pmlbottom_dom','directions':1,'axis':axis,
             'distance':f'({bottom:.17g}[m])-{axis}','thickness_m':thickness,'distance_at':lambda v:bottom-v}]


def apply_vertical_pml(model,bottom,top,thickness,dimension):
    from jpype import JInt
    c=model.java.component('comp1');old=c.coordSystem('pml1')
    settings={key:str(old.getString(key)) for key in ('stretchingType','wavelengthSourceType','typicalWavelength','PMLfactor','PMLgamma')}
    c.coordSystem().remove('pml1')
    specs=vertical_pml_spec(bottom,top,thickness,dimension)
    for s in specs:
        c.coordSystem().create(s['tag'],'geom1','PML');node=c.coordSystem(s['tag'])
        node.selection().named(s['selection'])
        node.set('ScalingType','userDefined');node.set('directions',JInt(1))
        node.setIndex('d',s['distance'],JInt(0));node.setIndex('dmax',f'{thickness:.17g}[m]',JInt(0))
        for key,value in settings.items():node.set(key,value)
    return {'variant':'explicit_vertical_only_PML','unchanged_scaling':settings,
            'nodes':[{k:v for k,v in s.items() if k!='distance_at'} for s in specs]}


def expression_values(model,coords,expression):
    """Finite expression extraction with the established6.4 selection ordering."""
    import jpype
    numer=model.java.result().numerical();tag='diagnostic_expr'
    if tag in list(numer.tags()):numer.remove(tag)
    numer.create(tag,'Interp');node=model.java.result().numerical(tag);coords=np.asarray(coords,float)
    try:
        node.set('expr',[expression]);node.set('data','dset1');node.set('edim',str(coords.shape[0]))
        node.set('ext',0.);node.set('matherr','on');node.selection().all()
        node.setInterpolationCoordinates(jpype.JArray(jpype.JDouble,2)(coords.tolist()))
        real=np.asarray(node.getData(),float)
        imag=np.asarray(node.getImagData(),float) if node.isComplex() else np.zeros_like(real)
        result=(real+1j*imag).ravel()
        if len(result)!=coords.shape[1] or not np.isfinite(result).all():raise ValueError('Incomplete or nonfinite expression extraction')
        return result
    finally:numer.remove(tag)


def pml_coordinate_audit(model,cfg,stats,explicit=False):
    """Report actual generated PML coordinates, never infer failure from settings."""
    dim=stats['dimension'];axis='z' if dim==3 else 'y';width=stats['width_m'];thick=cfg['comsol']['pml_nm']*1e-9
    rows=[]
    for side,boundary,sign in [('top',stats['top_m'],1),('bottom',stats['bottom_m'],-1)]:
        tag='pml'+side+'_explicit' if explicit else 'pml1'
        coords=[]
        for fraction in (.1,.5,.9):
            for lateral in (-.4,0.,.4):
                coords.append([lateral*width,0.,boundary+sign*fraction*thick] if dim==3 else [lateral*width,boundary+sign*fraction*thick])
        coords=np.array(coords).T;expressions={}
        for expression in ([f'{tag}.sDist',f'{tag}.sDist1',f'{tag}.sDist2',f'{tag}.sDist3']+
                [f'{tag}.{a}-{a}' for a in ('x','y','z')[:dim]]+
                [f'd({tag}.{a},{a})' for a in ('x','y','z')[:dim]]):
            try:
                values=expression_values(model,coords,expression)
                expressions[expression]={'real':values.real.tolist(),'imag':values.imag.tolist()}
            except Exception as exc:
                expressions[expression]={'unavailable':str(exc)[:700]}
        rows.append({'side':side,'tag':tag,'coordinates_m':coords.tolist(),'expressions':expressions})
    return {'source':'Actual generated COMSOL coordinate expressions from saved solution','rows':rows}
