"""Bounded full-field3D ports, with explicit complete propagating-mode audit.

Uniform controls have independent analytic acceptance. Nonuniform structures
must additionally converge mesh, port distance and independently extracted fields.
"""
import numpy as np
from .background import Z0


def uniform_port_plan(cfg,stats,pattern):
    if stats['dimension']!=3 or len(set(pattern))!=1 or set(pattern)-{'0','1'}:
        raise ValueError('This control requires uniform3D all-zero/all-one geometry')
    return periodic_port_plan(cfg,stats)


def propagating_orders(period,wavelength,index,max_channels=121):
    radius=float(index)*float(period)/float(wavelength)
    if not np.isfinite(radius) or radius<=0:raise ValueError('Positive finite optical dimensions required')
    if radius>np.sqrt(max_channels):raise ValueError('Periodic port order budget exceeded; small references only')
    bound=int(np.ceil(radius));result=[]
    for m in range(-bound,bound+1):
        for n in range(-bound,bound+1):
            gap=radius*radius-m*m-n*n
            if abs(gap)<1e-10:raise ValueError('Exactly grazing diffraction order requires a separate validated treatment')
            if gap>0:result.append((m,n))
    if 2*len(result)>max_channels:raise ValueError('Periodic port order budget exceeded')
    return result


def periodic_port_plan(cfg,stats):
    if stats['dimension']!=3:raise ValueError('Cartesian3D ports required')
    p=cfg['physics'];z=stats['top_m'];width=stats['width_m']
    channels={name:propagating_orders(width,cfg['si']['wavelength_m'],p[key],cfg['comsol'].get('reference3d_max_port_modes',121))
              for name,key in [('air','incident_n'),('substrate','substrate_n')]}
    return {'variant':'full_field_periodic_ports_all_propagating_modes','active_selection':'physical_domains',
            'source_z_m':z,'outgoing_z_m':stats['bottom_m'],'width_m':width,
            'source_amplitude_at_port':p['amplitude_V_per_m']*np.exp(2j*np.pi*p['incident_n']*z/(p['wavelength_nm']*1e-9)),
            'source_phase_rad':2*np.pi*p['incident_n']*z/(p['wavelength_nm']*1e-9),
            'prescribed_incident_power_W':p['amplitude_V_per_m']**2*p['incident_n']*width**2/(2*Z0),
            'expected_propagating_orders':channels,
            'limitations':'All propagating channels included; nonuniform evanescent tails require port-distance convergence'}


def order_pair(child):
    return int(str(child.getString('mOrder'))),int(str(child.getString('nOrder')))


def restrict_periodic_sides(component,stats):
    tolerance=max(stats['width_m'],stats['top_m']-stats['bottom_m'])*1e-7
    for tag in ('x_low','x_high','y_low','y_high'):
        selection=component.selection(tag)
        selection.set('zmin',stats['bottom_m']-tolerance)
        selection.set('zmax',stats['top_m']+tolerance)


def install_periodic_ports(model,cfg,stats,pattern):
    from jpype import JInt
    plan=periodic_port_plan(cfg,stats)
    c=model.java.component('comp1');ewfd=c.physics('ewfd')
    ewfd.selection().named('physical_domains')
    restrict_periodic_sides(c,stats)
    ewfd.prop('BackgroundField').set('SolveFor','fullField')
    ewfd.prop('BackgroundField').set('Eb',['0','0','0'])
    if 'pml1' in list(c.coordSystem().tags()):c.coordSystem().remove('pml1')
    width=stats['width_m'];tol=max(width,stats['top_m']-stats['bottom_m'])*1e-7
    for tag,z,excitation,name in [('inputport',stats['top_m'],'on','1'),('outputport',stats['bottom_m'],'off','2')]:
        selection=tag+'_face';c.selection().create(selection,'Box');node=c.selection(selection)
        node.set('entitydim',JInt(2));node.set('condition','inside')
        for axis in ('x','y'):
            node.set(axis+'min',-width/2-tol);node.set(axis+'max',width/2+tol)
        node.set('zmin',z-tol);node.set('zmax',z+tol)
        if len(node.entities())!=1:raise ValueError('Expected one complete plane port boundary')
        ewfd.create(tag,'Port',2);port=ewfd.feature(tag);port.selection().named(selection)
        for key,value in {'PortType':'Periodic','PortName':name,'PortExcitation':excitation,
                          'Polarization':'UserDefined','InputType':'E','alpha1_inc':'0','alpha2_inc':'0'}.items():
            port.set(key,value)
        port.set('Eampl',['1','0','0'])
        port.set('Pin',f"{plan['prescribed_incident_power_W']:.17g}[W]")
        port.set('Thetap',str(plan['source_phase_rad']) if excitation=='on' else '0')
        port.set('IncludeInAutomaticDiffractionOrderCalculation',True)
        port.set('n_mat','FromAdjacentDomain')
    source=ewfd.feature('inputport')
    source.set('DiffractionOrderSpecification','FromCurrentParameters')
    source.set('MaximumFrequency','UserDefined');source.set('fmax','c_const/lambda0')
    source.runCommand('addDiffractionOrders')
    names=set();generated={}
    for tag,side in [('inputport','air'),('outputport','substrate')]:
        port=ewfd.feature(tag);name=str(port.getString('PortName'))
        if name in names:raise ValueError('Duplicate port number')
        names.add(name);children=[];orders={};orthogonal=0
        for child_tag in port.feature().tags():
            child=port.feature(str(child_tag));kind=str(child.getType())
            if kind not in ('DiffractionOrder','OrthogonalPolarization'):continue
            name=str(child.getString('PortName'))
            if name in names:raise ValueError('Duplicate diffraction port number')
            names.add(name);row={'tag':str(child_tag),'type':kind,'PortName':name}
            if kind=='OrthogonalPolarization':orthogonal+=1
            else:
                pair=order_pair(child)
                component=str(child.getString('components'))
                row.update(order=list(pair),components=component)
                orders.setdefault(pair,set()).add(component)
            children.append(row)
        expected=set(plan['expected_propagating_orders'][side])-{(0,0)}
        if orthogonal<1 or set(orders)!=expected or any(v!={'inplane','outofplane'} for v in orders.values()):
            raise ValueError(f'Incomplete propagating port modes for {side}: {children}')
        generated[tag]=children
    plan['generated_diffraction_modes']=generated
    plan['source_amplitude_at_port']=[float(plan['source_amplitude_at_port'].real),float(plan['source_amplitude_at_port'].imag)]
    return plan


def install_uniform_ports(model,cfg,stats,pattern):
    uniform_port_plan(cfg,stats,pattern)
    return install_periodic_ports(model,cfg,stats,pattern)
