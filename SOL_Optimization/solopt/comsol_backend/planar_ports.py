"""Opt-in full-field periodic ports for physical 2D strip source audits.

No 3D path or historical scattered-field snapshot is changed. Native 2D
basis axes (x,y,z) point along physical (x,z,-y). Physical components are
(F_native_x,-F_native_z,F_native_y), so TE Ey is native -Ez.
"""
import numpy as np
from .background import Z0


def planar_propagating_orders(period_m,wavelength_m,index,max_orders=31):
    radius=float(index)*float(period_m)/float(wavelength_m)
    if not np.isfinite(radius) or radius<=0:raise ValueError('Positive finite optical dimensions required')
    if 2*int(np.ceil(radius))+1>max_orders:raise ValueError('2D port order budget exceeded')
    orders=[]
    for m in range(-int(np.ceil(radius)),int(np.ceil(radius))+1):
        gap=radius*radius-m*m
        if abs(gap)<1e-10:raise ValueError('Exactly grazing 2D order requires separate validation')
        if gap>0:orders.append(m)
    return orders


def planar_port_plan(cfg,stats,polarization='TE'):
    if stats['dimension']!=2 or not stats.get('periodic_boundaries'):
        raise ValueError('2D periodic strip required')
    if polarization not in ('TE','TM'):raise ValueError('Use physical TE/TM')
    p=cfg['physics'];width=stats['width_m'];phase=2*np.pi*p['incident_n']*stats['top_m']/cfg['si']['wavelength_m']
    value=p['amplitude_V_per_m']*np.exp(1j*phase)
    return {'variant':'full_field_2d_periodic_ports_all_propagating_modes','polarization':polarization,
            'active_selection':'physical_domains','source_z_m':stats['top_m'],'outgoing_z_m':stats['bottom_m'],
            'width_m':width,'native_electric_direction':[0.,0.,-1.] if polarization=='TE' else [1.,0.,0.],
            'physical_electric_direction':[0.,1.,0.] if polarization=='TE' else [1.,0.,0.],
            'source_phase_rad':float(phase),'source_amplitude_at_port':[float(value.real),float(value.imag)],
            'prescribed_incident_power_W_per_m':float(p['amplitude_V_per_m']**2*p['incident_n']*width/(2*Z0)),
            'expected_propagating_orders':{side:planar_propagating_orders(width,cfg['si']['wavelength_m'],p[key])
                 for side,key in [('air','incident_n'),('substrate','substrate_n')]},
            'limitations':'2D translational strip only; evanescent port tails and FEM/grid convergence remain independent checks'}


def install_planar_ports(model,cfg,stats,polarization='TE'):
    """Replace only the loaded model's 2D source; caller saves to a fresh path."""
    from jpype import JInt
    plan=planar_port_plan(cfg,stats,polarization)
    c=model.java.component('comp1');ewfd=c.physics('ewfd')
    ewfd.selection().named('physical_domains')
    ewfd.prop('BackgroundField').set('SolveFor','fullField')
    ewfd.prop('BackgroundField').set('Eb',['0','0','0'])
    if 'pml1' in list(c.coordSystem().tags()):c.coordSystem().remove('pml1')
    width=stats['width_m'];tol=max(width,stats['top_m']-stats['bottom_m'])*1e-7
    for tag in ('x_low','x_high'):
        c.selection(tag).set('ymin',stats['bottom_m']-tol)
        c.selection(tag).set('ymax',stats['top_m']+tol)
    for tag,z,excitation,name in [('inputport',stats['top_m'],'on','1'),('outputport',stats['bottom_m'],'off','2')]:
        selection=tag+'_edge';c.selection().create(selection,'Box');node=c.selection(selection)
        node.set('entitydim',JInt(1));node.set('condition','inside')
        node.set('xmin',-width/2-tol);node.set('xmax',width/2+tol)
        node.set('ymin',z-tol);node.set('ymax',z+tol)
        if len(node.entities())!=1:raise ValueError('Expected one complete 2D port edge')
        ewfd.create(tag,'Port',1);port=ewfd.feature(tag);port.selection().named(selection)
        for key,value in {'PortType':'Periodic','PortName':name,'PortExcitation':excitation,
                          'Polarization':'UserDefined','InputType':'E','alpha_inc':'0'}.items():port.set(key,value)
        port.set('Eampl',[str(value) for value in plan['native_electric_direction']])
        port.set('Pin',f"{plan['prescribed_incident_power_W_per_m']:.17g}[W/m]")
        port.set('Thetap',str(plan['source_phase_rad']) if excitation=='on' else '0')
        port.set('IncludeInAutomaticDiffractionOrderCalculation',True)
        port.set('n_mat','FromAdjacentDomain')
    source=ewfd.feature('inputport')
    source.set('DiffractionOrderSpecification','FromCurrentParameters')
    source.set('MaximumFrequency','UserDefined');source.set('fmax','c_const/lambda0')
    source.runCommand('addDiffractionOrders')
    generated={};names={'1','2'}
    for tag,side in [('inputport','air'),('outputport','substrate')]:
        port=ewfd.feature(tag);children=[];orders={};orthogonal=0
        for child_tag in port.feature().tags():
            child=port.feature(str(child_tag));kind=str(child.getType())
            if kind not in ('DiffractionOrder','OrthogonalPolarization'):continue
            name=str(child.getString('PortName'))
            if name in names:raise ValueError('Duplicate 2D port number')
            names.add(name);row={'tag':str(child_tag),'type':kind,'PortName':name}
            if kind=='OrthogonalPolarization':orthogonal+=1
            else:
                order=int(str(child.getString('mOrder')));component=str(child.getString('components'))
                row.update(order=order,components=component);orders.setdefault(order,set()).add(component)
            children.append(row)
        expected=set(plan['expected_propagating_orders'][side])-{0}
        if orthogonal<1 or set(orders)!=expected or any(v!={'inplane','outofplane'} for v in orders.values()):
            raise ValueError(f'Incomplete 2D propagating ports for {side}: {children}')
        generated[tag]=children
    plan['generated_diffraction_modes']=generated
    return plan
