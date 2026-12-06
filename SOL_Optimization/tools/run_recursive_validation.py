"""Portable one-command Python-only recursive validation/replay; never starts FEM."""
from pathlib import Path
import argparse,json,subprocess,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.comsol_backend.worker import new_run
from solopt.configuration import write_json
from solopt.response_database.store import file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',help='Explicitly resume an existing campaign without overwriting source data')
    for name in('equivalence','compression','spectrum'):parser.add_argument('--'+name,help='Explicit saved result to reuse, zero solves for this stage')
    parser.add_argument('--skip-4p6',action='store_true')
    a=parser.parse_args();root=Path(__file__).resolve().parents[1]
    out=Path(a.run_dir).resolve()if a.run_dir else new_run(root/'results','recursive_campaign')
    if not out.is_relative_to(root/'results'):raise ValueError('Campaign directory must remain in project results')
    out.mkdir(exist_ok=True);print(out,flush=True)
    progress=out/'progress.json';state=json.loads(progress.read_text())if progress.is_file()else{'new_FEM_solves':0,'stages':{}}
    def local(path):
        p=Path(path);candidate=root/'results'/p.name
        return candidate if candidate.is_dir()else p.resolve()
    def stage(name,args,explicit=None):
        if explicit:path=local(explicit)
        elif name in state['stages']:path=local(state['stages'][name]['directory'])
        else:
            lines=[]
            with(out/(name+'.log')).open('w',encoding='utf8')as log:
                proc=subprocess.Popen([sys.executable,'-X','utf8',str(root/'tools'/args[0]),*args[1:]],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8')
                for line in proc.stdout:
                    log.write(line);log.flush();lines.append(line.rstrip());print(line,end='',flush=True)
                proc.wait()
            if proc.returncode:raise RuntimeError('Stage failed, evidence/log preserved: '+name)
            path=Path(next(line for line in lines if line.strip())).resolve()
        if not(path/'summary.json').is_file():raise ValueError('Missing completed stage summary: '+str(path))
        digest=file_hash(path/'summary.json')
        if name in state['stages'] and state['stages'][name]['sha256']!=digest:raise ValueError('Saved stage content changed: '+name)
        state['stages'][name]={'directory':str(path),'sha256':digest,'explicit_reuse':bool(explicit)}
        write_json(progress,state);return path
    eq=stage('equivalence',['benchmark_recursive_vie.py'],a.equivalence)
    args=['benchmark_compressed_vie.py','--equivalence',str(eq)]
    if a.skip_4p6:args.append('--skip-4p6')
    comp=stage('compression',args,a.compression)
    spectrum=stage('spectrum',['check_large_spectrum.py'],a.spectrum)
    report=stage('report',['summarize_recursive_vie.py','--equivalence',str(eq),'--compression',str(comp),'--spectrum',str(spectrum)])
    state['report']=str(report/'report.html');state['full160um_SOL_validated']=False
    write_json(progress,state)
    print('Report:',state['report'],flush=True)


if __name__=='__main__':main()
