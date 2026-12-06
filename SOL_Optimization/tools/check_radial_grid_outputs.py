"""Serial bounded2.3um radialA/B representation and ranking checks, not160um."""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
import numpy as np
import psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.comsol_backend.worker import new_run
from solopt.configuration import write_json
from solopt.propagation.observables import DownwardOrders,compare_outputs,rank_candidates


def require_matching_case(cfg,summary,preflight,expected,code,grid):
    from copy import deepcopy
    for key in ('physics','geometry','target','propagation','si'):
        wanted=deepcopy(expected[key])
        if key=='geometry':wanted['binary_pattern']=code
        if cfg.get(key)!=wanted:raise ValueError('Prior radial case contract mismatch: '+key)
    solve=summary['solve_info']
    if preflight.get('source_grid_requested')!=grid or solve.get('unknowns')!=3*grid*grid*24:
        raise ValueError('Prior radial discretization must match XY grid and24axial cells')
    if not solve.get('converged') or solve.get('reference_fields_used') is not False:
        raise ValueError('Prior radial case is not a converged input-only prediction')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prior-A64')
    parser.add_argument('--inspect-dir',help='Read-only identity checks of saved comparisons; no new solves')
    a=parser.parse_args();root=Path(__file__).resolve().parents[1]
    if a.inspect_dir:
        from solopt.configuration import load_config
        prior=json.loads((Path(a.inspect_dir)/'summary.json').read_text())
        expected=load_config(root/'configs/output_radial_2p3um.json')
        codes={'A':'01000111110000010','B':'10110111110001101'}
        for label,row in prior['cases'].items():
            local=root/'results'/Path(row['directory']).name
            if not local.is_dir():raise ValueError('Missing local radial evidence: '+str(local))
            require_matching_case(json.loads((local/'config_snapshot.json').read_text()),
                json.loads((local/'summary.json').read_text()),json.loads((local/'preflight.json').read_text()),
                expected,codes[label[0]],int(label[1:]))
        print(json.dumps({'verified_cases':len(prior['cases']),'new_FEM_solves':0,'new_VIE_solves':0}))
        return
    if not a.prior_A64:parser.error('--prior-A64 or --inspect-dir required')
    out=new_run(root/'results','radial_output_comparison')
    print(out,flush=True);directories={'A64':Path(a.prior_A64).resolve()};codes={'A':'01000111110000010','B':'10110111110001101'}
    from solopt.configuration import load_config
    expected=load_config(root/'configs/output_radial_2p3um.json')
    prior=directories['A64']
    require_matching_case(json.loads((prior/'config_snapshot.json').read_text()),
        json.loads((prior/'summary.json').read_text()),json.loads((prior/'preflight.json').read_text()),expected,codes['A'],64)
    write_json(out/'request.json',{'prior_A64':str(directories['A64']),'codes':codes,'xy_levels':[64,96],
        'z_cells':24,'new_FEM_solves':0,'scope':'2.3um square-clipped periodic radial patterns; not160umSOL'})
    for label in ('B64','A96','B96'):
        command=[sys.executable,'-X','utf8',str(root/'tools/run_grid_vie.py'),'--config','configs/output_radial_2p3um.json',
            '--pattern',codes[label[0]],'--grid-xy',label[1:],'--z-cells','24','--max-iterations','900']
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');samples=[];started=time.monotonic();aborted=None
        with (out/(label+'.log')).open('w',encoding='utf8') as log:
            proc=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            while proc.poll() is None:
                try:rss=psutil.Process(proc.pid).memory_info().rss
                except psutil.Error:rss=0
                free=psutil.virtual_memory().available;samples.append([time.monotonic()-started,rss,free])
                if rss>2e9 or free<1.5e9 or time.monotonic()-started>900:
                    aborted='resource_or_time_guard';proc.kill();break
                time.sleep(.5)
            proc.wait()
        np.savetxt(out/(label+'_resources.csv'),samples,delimiter=',',header='seconds,rss_bytes,available_bytes')
        write_json(out/(label+'_execution.json'),{'exit_code':proc.returncode,'aborted':aborted,'new_FEM_solves':0})
        if proc.returncode or aborted:raise RuntimeError('Preserved failed radial check: '+str(out/(label+'.log')))
        directories[label]=Path((out/(label+'.log')).read_text(encoding='utf8').splitlines()[0])
        print(label,directories[label],flush=True)
    rows={};changes={}
    for label,path in directories.items():
        cfg=json.loads((path/'config_snapshot.json').read_text());summary=json.loads((path/'summary.json').read_text())
        require_matching_case(cfg,summary,json.loads((path/'preflight.json').read_text()),expected,codes[label[0]],int(label[1:]))
        from scipy.constants import c,mu_0
        p=cfg['physics'];pin=p['incident_n']*abs(p['amplitude_V_per_m'])**2*cfg['si']['period_m']**2/(2*mu_0*c)
        if not np.isclose(summary['power']['incident_power_W'],pin,rtol=1e-12,atol=0):
            raise ValueError('Prior radial incident power does not match contract')
        rows[label]={'directory':str(path),'summary':summary}
    for code in 'AB':
        low=directories[code+'64'];high=directories[code+'96'];cfg=json.loads((high/'config_snapshot.json').read_text())
        with np.load(low/'prediction.npz') as f:
            s=DownwardOrders.from_components(f['qx_m'],f['qy_m'],f['E_orders'],f['H_orders'],cfg['si']['period_m'],
                cfg['si']['wavelength_m'],cfg['physics']['substrate_n'],float(f['source_depth_m']))
        with np.load(high/'prediction.npz') as f:
            x=f['x_m'];er=f['E'];hr=f['H']
        e,h=s.fields_at(cfg['si']['focal_depth_m'],x,x)
        changes[code]=compare_outputs(e,h,er,hr,x,x,cfg['si']['disk_radii_m'],rows[code+'96']['summary']['power']['incident_power_W'])
    rankings={}
    for disk,metric in enumerate(('eta_500','eta_1000')):
        rankings[metric]={}
        for level in ('64','96'):
            rank=rank_candidates([{'name':c,'eta':rows[c+level]['summary']['design_plane_disk_metrics']['eta'][disk],'error_bound':None} for c in 'AB'])
            rankings[metric][level]=rank
        rankings[metric]['same_measured_order']=[r['name'] for r in rankings[metric]['64']['ordered_candidates']]==[r['name'] for r in rankings[metric]['96']['ordered_candidates']]
    write_json(out/'summary.json',{'cases':rows,'representation_changes':changes,'rankings':rankings,
        'new_FEM_solves':0,'independent_reference_at_this_period':False,'full160um_model_validated':False,
        'scope':'Numerical self-convergence only; small200nm independent FEM calibration does not prove this entire geometry set accurate',
        'production_authorized':False})


if __name__=='__main__':main()
