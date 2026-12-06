"""One-command bounded Python benchmark, or saved-data report replay only."""
from pathlib import Path
import argparse,subprocess,sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',help='Only re-audit and render saved data; no new VIE/FEM')
    p.add_argument('--skip-large',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if a.campaign:
        campaign=Path(a.campaign)
        local=root/'results'/campaign.name
        if local.is_dir():campaign=local
    else:
        cmd=[sys.executable,'-X','utf8',str(root/'tools/benchmark_projected_vie.py')]
        if a.skip_large:cmd.append('--skip-large')
        lines=[]
        process=subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8')
        for line in process.stdout:print(line,end='',flush=True);lines.append(line.rstrip())
        process.wait()
        if process.returncode:raise SystemExit(process.returncode)
        campaign=Path(next(v for v in lines if v.strip()))
    result=subprocess.run([sys.executable,'-X','utf8',str(root/'tools/summarize_projected_vie.py'),'--campaign',str(campaign)],cwd=root)
    raise SystemExit(result.returncode)


if __name__=='__main__':main()
