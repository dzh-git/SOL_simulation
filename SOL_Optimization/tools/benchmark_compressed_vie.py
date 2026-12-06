"""Serial compression, withheld-code,128-grid and conditional4.6um checks."""
from pathlib import Path
import argparse,json,os,sys,time,subprocess,shutil
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.comsol_backend.worker import new_run
from solopt.configuration import write_json,normalized
from solopt.propagation.observables import complex_field_error,compare_outputs
from solopt.response_database.store import file_hash


def compare(a,b,cfg):
    with np.load(Path(a)/'prediction.npz')as f:pred={k:f[k]for k in f.files}
    with np.load(Path(b)/'prediction.npz')as f:ref={k:f[k]for k in f.files}
    pin=json.loads((Path(b)/'summary.json').read_text())['power']['incident_power_W']
    return {'outgoing':complex_field_error(pred['E_orders'],pred['H_orders'],ref['E_orders'],ref['H_orders']),
        'design_plane':compare_outputs(pred['E'],pred['H'],ref['E'],ref['H'],ref['x_m'],ref['x_m'],cfg['si']['disk_radii_m'],pin)}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--equivalence',required=True)
    parser.add_argument('--resume-cases',nargs='+',help='Reuse only completed compatible cases, into a fresh campaign directory')
    parser.add_argument('--preconditioner',choices=['diagonal','column'],default='diagonal')
    parser.add_argument('--ranks',nargs='+',type=int,default=[4,8])
    parser.add_argument('--skip-4p6',action='store_true');a=parser.parse_args()
    root=Path(__file__).resolve().parents[1];eq=Path(a.equivalence).resolve()
    out=new_run(root/'results','compressed_vie');print(out,flush=True)
    snapshot=out/'code_snapshot';shutil.copytree(root/'solopt',snapshot/'solopt',ignore=shutil.ignore_patterns('__pycache__'))
    write_json(out/'source_hashes.json',{str(p.relative_to(snapshot)):file_hash(p)for p in snapshot.rglob('*.py')})
    cfg=json.loads((eq/'A_recursive/request.json').read_text())['config'];codes={'A':'01000111110000010','B':'10110111110001101','C':'10101010101010101'}
    from solopt.coupling.grid_vie import require_lossless_physics
    require_lossless_physics(cfg['physics'])
    records={};comparisons={};summary={'cases':records,'comparisons':comparisons,'new_FEM_solves':0,'production_authorized':False}
    write_json(out/'request.json',{'equivalence':str(eq),'codes':codes,'base_config':cfg,'guard_rss_gb':5.5,'guard_free_gb':1.5})
    ranks=sorted(set(a.ranks))
    if not ranks or any(r<1 or r>=24 for r in ranks):parser.error('Reduced axial ranks must be1..23')
    def run(label,code,n=96,rank=24,mirror=True,material=True,pre=None,config=cfg):
        pre=pre or a.preconditioner
        folder=out/label;folder.mkdir()
        options={'material_only':material,'mirror':mirror,'basis_size':rank,
            'nyquist_policy':'symmetric'if mirror else'legacy','preconditioner':pre}
        if a.resume_cases:
            old=next((Path(base)/label for base in a.resume_cases if all((Path(base)/label/name).is_file()for name in('request.json','summary.json','execution.json','prediction.npz'))),None)
            if old is not None:
                prior=json.loads((old/'request.json').read_text());result=json.loads((old/'summary.json').read_text());execution=json.loads((old/'execution.json').read_text())
                compatible=(prior['config']==config and prior['pattern']==code and prior['n']==n and prior['nz']==24
                    and prior['kernel']=='recursive' and all(prior.get('options',{}).get(k)==v for k,v in options.items()if k!='preconditioner')
                    and result['solve_info']['converged'] and result['solve_info']['relative_residual']<=1e-5 and execution['exit_code']==0)
                if not compatible:raise ValueError('Completed case contract mismatch: '+label)
                for name in('request.json','summary.json','prediction.npz','execution.json','resources.csv','console.log'):
                    if(old/name).is_file():shutil.copy2(old/name,folder/name)
                write_json(folder/'reused.json',{'source':str(old.resolve()),'sha256':file_hash(old/'prediction.npz'),
                    'requested_preconditioner':pre,'actual_preconditioner':prior['options']['preconditioner'],
                    'note':'Compatible converged equation reused; originalpreconditioner/time not relabeled'})
                records[label]={'execution':execution,'directory':folder.name,'options':prior['options'],'summary':result,'reused':True}
                print('REUSED',label,flush=True);return folder
        req={'snapshot':str(snapshot),'config':config,'pattern':code,'n':n,'nz':24,'kernel':'recursive',
            'max_iterations':1800,'options':options,'output':str(folder)}
        write_json(folder/'request.json',req);samples=[];aborted=None;started=time.monotonic()
        with (folder/'console.log').open('w',encoding='utf8')as log:
            proc=subprocess.Popen([sys.executable,'-X','utf8',str(root/'tools/benchmark_recursive_vie.py'),'--_worker',str(folder/'request.json')],
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            while proc.poll()is None:
                try:
                    process=psutil.Process(proc.pid);tree=[process]+process.children(recursive=True)
                    rss=sum(p.memory_info().rss for p in tree if p.is_running())
                except psutil.Error:rss=0
                free=psutil.virtual_memory().available;samples.append([time.monotonic()-started,rss,free])
                if rss>5.5e9 or free<1.5e9 or time.monotonic()-started>(900 if n>=192 else 1800):
                    aborted='resource_or_time_guard';proc.kill();break
                time.sleep(.1)
            proc.wait()
        np.savetxt(folder/'resources.csv',samples,delimiter=',',header='seconds,rss_bytes,available_bytes')
        execution={'exit_code':proc.returncode,'aborted':aborted,'wall_seconds':time.monotonic()-started,
            'sampled_peak_rss_bytes':max(v[1]for v in samples),'min_available_bytes':min(v[2]for v in samples),'rss_scope':'worker plus process descendants'}
        write_json(folder/'execution.json',execution);records[label]={'execution':execution,'directory':folder.name,'options':options}
        if proc.returncode or aborted:
            write_json(out/'summary.json',summary);print('FAILED',label,flush=True);return None
        records[label]['summary']=json.loads((folder/'summary.json').read_text())
        write_json(out/'summary.json',summary)
        print(label,'seconds',execution['wall_seconds'],'peak',execution['sampled_peak_rss_bytes'],
            'iterations',records[label]['summary']['solve_info']['iterations'],flush=True)
        return folder
    # Exact material-only coordinate elimination on the original Nyquist policy.
    material=run('A_material',codes['A'],mirror=False,pre='diagonal')
    if material:comparisons['A_material_vs_legacy']=compare(material,eq/'A_recursive',cfg)
    cached_column=False
    for base in a.resume_cases or[]:
        prior=Path(base)/'A_mirror24/request.json'
        if prior.is_file() and json.loads(prior.read_text()).get('options',{}).get('preconditioner')=='column':cached_column=True
    control=run('A_mirror24_diagonal_control',codes['A'],pre='diagonal')if a.preconditioner=='column'or cached_column else None
    references={};passing={r:True for r in ranks}
    for code in 'ABC':
        legacy=(eq/(code+'_recursive'))if code in'AB'else run('C_legacy_material',codes[code],mirror=False,pre='diagonal')
        full=run(code+'_mirror24',codes[code])
        if full is None or legacy is None:raise RuntimeError('Full-basis reference failed; preserve evidence and stop this campaign')
        references[code]=full
        if code=='A' and control:comparisons['A_preconditioner_only_change']=compare(control,full,cfg)
        comparisons[code+'_Nyquist_discretization_change']=compare(full,legacy,cfg)
        for rank in ranks:
            folder=run(code+f'_basis{rank}',codes[code],rank=rank)
            if folder is None:passing[rank]=False;continue
            result=compare(folder,full,cfg);comparisons[code+f'_basis{rank}_vs24']=result
            passing[rank]&=result['design_plane']['power_density_relative_L2']<.01
        write_json(out/'summary.json',summary)
    selected=next((r for r in ranks if passing[r]),24)
    summary['selected_axial_rank']=selected;summary['compression_image_working_budget']=.01
    for code in'AB':
        fine=run(code+'_128',codes[code],n=128,rank=selected)
        coarse=out/(code+f'_basis{selected}')if selected<24 else references[code]
        if fine:comparisons[code+'_96_to128']=compare(coarse,fine,cfg)
    write_json(out/'summary.json',summary)
    if not a.skip_4p6:
        large=json.loads(json.dumps(cfg));large.pop('si',None);large['geometry']['period_um']=4.6
        large['geometry']['binary_pattern']=None;large=normalized(large)
        count=int(np.ceil(large['si']['period_m']/np.sqrt(2)/large['si']['cell_width_m']))
        code=(codes['A']*3)[:count]
        first=run('A_4p6_192',code,n=192,rank=selected,config=large)
        if first:
            second=run('A_4p6_256',code,n=256,rank=selected,config=large)
            if second:comparisons['4p6_192_to256']=compare(first,second,large)
    summary['full160um_model_validated']=False
    write_json(out/'summary.json',summary)


if __name__=='__main__':main()
