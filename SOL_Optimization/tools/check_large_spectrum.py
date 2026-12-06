"""Analytic160um spectrum test, NOT a solved160um device or COMSOL field."""
from pathlib import Path
import argparse,json,os,sys,time,subprocess
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import psutil
from scipy.constants import c,mu_0
from scipy.special import j1
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.comsol_backend.worker import new_run
from solopt.configuration import write_json
from solopt.propagation.observables import DownwardOrders
from solopt.objectives.power import disk_powers,downward_poynting


def worker(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(folder);period=160e-6;w=405e-9;n=2.544217266837;depth=350e-6;source=100e-9
    orders=np.array([[0,0],[1000,0],[-1000,0],[0,1000],[0,-1000],[333,444],[-333,-444],[17,-29]])
    q=2*np.pi*orders/period;k=2*np.pi*n/w;beta=np.sqrt(k*k-(q*q).sum(axis=1));kv=np.stack([q[:,0],q[:,1],-beta],axis=1)
    polarization=np.array([1.,0.,0.])[None,:]-(kv/k)*(kv[:,0:1]/k)
    polarization/=np.linalg.norm(polarization,axis=1)[:,None]
    amplitude=np.array([1.,.15,.14,.18,.16,.12,.11,.07])
    e=(polarization*amplitude[:,None]*np.exp(1j*beta*(depth-source))[:,None]).T
    h=np.cross(kv,e.T).T/(2*np.pi*c/w*mu_0)
    spectrum=DownwardOrders.from_components(q[:,0],q[:,1],e,h,period,w,n,source)
    pin=period**2/(2*mu_0*c);records=[]
    # Exact disk integral of every plane-wave cross term, via2J1(QR)/(QR).
    ec=e*np.exp(-1j*beta*(depth-source));hc=h*np.exp(-1j*beta*(depth-source))
    cross=ec[0,:,None]*hc[1,None,:].conj()-ec[1,:,None]*hc[0,None,:].conj()
    difference=np.linalg.norm(q[:,None,:]-q[None,:,:],axis=-1);exact=[]
    for radius in (250e-9,500e-9):
        t=difference*radius;factor=np.ones_like(t);nonzero=t!=0;factor[nonzero]=2*j1(t[nonzero])/t[nonzero]
        exact.append(float(-.5*np.real(np.sum(cross*factor))*np.pi*radius**2/pin))
    for size in (128,256,512):
        x=(np.arange(size)+.5)*1.2e-6/size-.6e-6;started=time.perf_counter()
        ee,hh=spectrum.fields_at(depth,x,x,method='czt',spectral_shape=(2011,2011))
        seconds=time.perf_counter()-started;er,hr=spectrum.fields_at(depth,x,x,method='direct')
        error=float(np.linalg.norm(ee-er)/np.linalg.norm(er))
        metrics=disk_powers(ee,hh,x,x,[250e-9,500e-9],pin)
        records.append({'target_size':size,'CZT_seconds':seconds,'E_vs_direct_relative':error,
            'H_vs_direct_relative':float(np.linalg.norm(hh-hr)/np.linalg.norm(hr)),
            'disk_metrics':metrics,'eta_absolute_error_vs_Bessel':np.abs(np.array(metrics['eta'])-exact).tolist()})
        if size==256:
            np.savez_compressed(out/'analytic_design_plane.npz',x_m=x,E=ee,H=hh,orders_xy=orders,source_E=e,source_H=h,
                metadata_json=json.dumps({'source':'ANALYTIC SYNTHETIC MODES, notCOMSOL, not a solvedSOL','period_m':period,'target_depth_m':depth}))
            fig,ax=plt.subplots(figsize=(6,5),constrained_layout=True);im=ax.imshow(downward_poynting(ee,hh),origin='lower',extent=[-.6,.6,-.6,.6])
            ax.set(title='Analytic160um-period modes at350um (NOT a device)',xlabel='x(um)',ylabel='y(um)');fig.colorbar(im,ax=ax,label='DownwardW/m2')
            fig.savefig(out/'analytic_plane.png',dpi=145);plt.close(fig)
    write_json(out/'summary.json',{'source':'Analytic constructed spectrum only','records':records,'exact_Bessel_disk_eta':exact,
        'spectral_shape':[2011,2011],'period_m':period,'target_depth_m':depth,'source_depth_m':source,
        'new_FEM_solves':0,'new_structure_solves':0,'full160um_SOL_validated':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--_worker');a=parser.parse_args()
    if a._worker:worker(a._worker);return
    root=Path(__file__).resolve().parents[1];out=new_run(root/'results','large_spectrum');print(out,flush=True)
    started=time.monotonic();samples=[];aborted=None
    with (out/'console.log').open('w',encoding='utf8')as log:
        proc=subprocess.Popen([sys.executable,'-X','utf8',__file__,'--_worker',str(out)],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        while proc.poll()is None:
            try:rss=psutil.Process(proc.pid).memory_info().rss
            except psutil.Error:rss=0
            free=psutil.virtual_memory().available;samples.append([time.monotonic()-started,rss,free])
            if rss>5.5e9 or free<1.5e9 or time.monotonic()-started>900:aborted='guard';proc.kill();break
            time.sleep(.1)
        proc.wait()
    np.savetxt(out/'resources.csv',samples,delimiter=',',header='seconds,rss_bytes,available_bytes')
    write_json(out/'execution.json',{'exit_code':proc.returncode,'aborted':aborted,'sampled_peak_rss_bytes':max(v[1]for v in samples),
        'min_available_bytes':min(v[2]for v in samples),'seconds':time.monotonic()-started,'new_FEM_solves':0})
    if proc.returncode or aborted:raise RuntimeError('Preserved analytic spectrum failure '+str(out))


if __name__=='__main__':main()
