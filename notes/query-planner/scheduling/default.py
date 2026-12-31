import csv,os,sys,subprocess,time,statistics,tempfile
from pathlib import Path
if len(sys.argv)==1:
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow('host,mask,cpus,physical,default,max,policy,request,sessions,blas,latency_ms,cpu_ms,throughput,peak_MiB,fork_workers'.split(','))
    for affinity in ('0-3','0,1,8,9','0,1'):
        for sessions,blas in ((1,1),(2,1),(1,2)):
            if affinity=='0,1' and (sessions>1 or blas>1):continue
            with tempfile.TemporaryDirectory() as tmp:
                env=dict(os.environ,OPENBLAS_NUM_THREADS=str(blas),OMP_WAIT_POLICY="PASSIVE")
                env.pop('OMP_NUM_THREADS',None)
                procs=[subprocess.Popen(['taskset','-c',affinity,sys.executable,'-S',__file__,tmp,str(i),str(sessions)],env=env,stdout=subprocess.PIPE,text=True) for i in range(sessions)]
                output=[p.communicate(timeout=90)[0] for p in procs]
                assert all(p.returncode==0 for p in procs)
                for trials in zip(*(list(csv.reader(s.splitlines())) for s in output)):
                    a=trials[0]
                    ms=[float(x[6]) for x in trials]
                    cpu=[float(x[7]) for x in trials]
                    out.writerow(['python',affinity,*a[:6],sessions,blas,round(statistics.mean(ms),3),round(statistics.mean(cpu),3),round(1000*sessions/max(ms),2),round(max(float(x[8]) for x in trials),2),a[9]])
                sys.stdout.flush()
    sys.exit()
import numpy as np
import pandas as pd
import XtX,resource
from XtX import _core
from formulaic import model_matrix
folder,ident,sessions = sys.argv[1:]
cores=os.sched_getaffinity(0)
physical=len({tuple(Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/{k}').read_text().strip() for k in ('physical_package_id','core_id')) for cpu in cores})
default=XtX.options()['threads']
limit=_core.max_threads()
assert limit==len(cores) and default==(limit+1)//2
fork_value=""
if len(list(Path("/proc/self/task").iterdir()))==1:
    pid=os.fork()
    if pid==0:
        XtX.options(threads=0)
        os._exit(int(XtX.options()['threads']!=1))
    assert os.waitpid(pid,0)[1]==0
    fork_value=1
rng=np.random.default_rng(190)
n=262144
d=pd.DataFrame(dict(x=rng.normal(size=n),i=rng.integers(1,9,n),b=rng.random(n)<.5,g=pd.Categorical(rng.integers(0,16,n))))
D=model_matrix("~x*g+i+b",d,materializer=XtX.FormulaicMaterializer)
y=rng.normal(size=n)
X=np.asarray(D); eye=np.eye(D.p)
target=np.linalg.solve(X.T@X + eye,X.T@y)
def fit():return np.linalg.solve(D.crossprod()+eye,D.T@y)
def barrier(name):
    Path(folder,name+'-'+ident).touch()
    start=time.perf_counter()
    while len(list(Path(folder).glob(name+'-*')))<int(sessions):
        time.sleep(.001)
        if time.perf_counter()-start>30:raise RuntimeError("peer failed")
for name,t in [('default',default),('serial',1),('all',0),('physical',physical)]:
    if name!='default':XtX.options(threads=t)
    request=XtX.options()['threads']
    saved=_core.blas_threads()
    np.testing.assert_allclose(fit(),target,rtol=1e-8,atol=1e-9)
    barrier(name)
    start=time.perf_counter();cpu=time.process_time()
    for _ in range(25):fit()
    used=(time.process_time()-cpu)*40
    wall=(time.perf_counter()-start)*40
    assert saved==_core.blas_threads()
    print(len(cores),physical,default,limit,name,request,wall,used,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,fork_value if name=="all" else '',sep=',')
