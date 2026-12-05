"""Known-current partition of the original fixed-K4 RCWA A/B experiment.

Independent Python calculation, NOT COMSOL, NOT a self-consistent block solver.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.coupling.rcwa1d import RCWA1D
from solopt.coupling.polarization import partition_radiation
from solopt.configuration import write_json
from solopt.comsol_backend.worker import new_run
from solopt.response_database.store import file_hash


def rms(v):
    return float(np.linalg.norm(v)/np.sqrt(v.shape[-1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',required=True,help='Saved original17-bit planar task.json')
    parser.add_argument('--harmonics',nargs='+',type=int,default=[241,321])
    args=parser.parse_args();task_path=Path(args.task).resolve()
    task=json.loads(task_path.read_text(encoding='utf8'))
    a,b='01000111110000010','10110111110001101'
    if task['pattern']!=a:parser.error('Use the original fixed-K4 reference task')
    if any(n<21 or n>321 or n%2!=1 for n in args.harmonics):parser.error('Odd total harmonics21..321')
    out=new_run(Path(__file__).resolve().parents[1]/'results','polarization_partition')
    dr=task['config']['geometry']['cell_width_nm']*1e-9
    depth=task['config']['comsol']['extraction_depth_nm']*1e-9
    x=(np.arange(8)+.5)*dr/8-dr/2;E0=task['config']['physics']['amplitude_V_per_m']
    rows=[];last={}
    write_json(out/'request.json',{'task':task,'task_sha256':file_hash(task_path),
        'patterns':[a,b],'harmonics_total':args.harmonics,'x_m':x.tolist(),'physical_z_m':-depth,
        'scope':'Independent RCWA known polarization decomposition, not COMSOL and not global-block solve',
        'production_authorized':False})
    for n in sorted(set(args.harmonics)):
        for pol in ('TE','TM'):
            solvers=[RCWA1D.from_task(dict(task,pattern=code),pol,n) for code in (a,b)]
            all_fields=[s.fields(x,-depth)[0] for s in solvers]
            radiation=[];closure=[];quad=[]
            for s,total in zip(solvers,all_fields):
                windows={'all':(-s.period_m/2,s.period_m/2),
                         'central9':(-4.5*dr,4.5*dr),'target':(-.5*dr,.5*dr)}
                parts={k:partition_radiation(s,w,x,-depth,80) for k,w in windows.items()}
                background=np.zeros_like(total)
                background[1 if pol=='TE' else 0]=2*s.na/(s.na+s.ng)*s.amplitude*np.exp(-1j*s.k0*s.ng*depth)
                closure.append(rms(total-background-parts['all'])/abs(E0))
                quadrature=partition_radiation(s,windows['all'],x,-depth,120)
                quad.append(rms(quadrature-parts['all'])/abs(E0))
                radiation.append(parts)
            diff=all_fields[1]-all_fields[0]
            central=radiation[1]['central9']-radiation[0]['central9']
            full=radiation[1]['all']-radiation[0]['all']
            target=radiation[1]['target']-radiation[0]['target']
            outer=full-central
            row={'harmonics_total':n,'polarization':pol,'total_difference_over_E0':rms(diff)/abs(E0),
                'central9_current_contribution_over_E0':rms(central)/abs(E0),
                'outer_current_contribution_over_E0':rms(outer)/abs(E0),
                'target_current_contribution_over_E0':rms(target)/abs(E0),
                'full_structure_reconstruction_errors_over_E0':closure,
                'difference_reconstruction_error_over_E0':rms(diff-central-outer)/abs(E0),
                'quadrature80_to120_changes_over_E0':quad,
                'RCWA_power':[s.power for s in solvers]}
            key=pol
            if key in last:
                row['change_from_previous_harmonics']={k:row[k]-last[key][k] for k in
                    ('total_difference_over_E0','central9_current_contribution_over_E0',
                     'outer_current_contribution_over_E0','target_current_contribution_over_E0')}
            last[key]=row;rows.append(row)
            np.savez_compressed(out/f'{pol}_N{n}.npz',x_m=x,total_E_A=all_fields[0],total_E_B=all_fields[1],
                total_difference=diff,central9_current_difference_contribution=central,
                outer_current_difference_contribution=outer,target_current_difference_contribution=target,
                reconstructed_difference=central+outer,
                metadata_json=json.dumps({'source':'Independent Python RCWA polarization radiation, NOT COMSOL',
                    'normalization':'vector RMS / prescribed incident |E0|','rows':row}))
            write_json(out/'summary.json',{'rows':rows,'production_authorized':False,
                'self_consistent_block_solver_implemented':False,
                'limitation':'Currents taken from complete RCWA solves; modal truncation partition uses Li normal-D factorization.'})
            print(json.dumps(row),flush=True)
    print(out,flush=True)


if __name__=='__main__':main()
