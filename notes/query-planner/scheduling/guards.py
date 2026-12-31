"""Load the native module before any helper library can start a background pool."""
import importlib.util,os,signal,time
from pathlib import Path
path=next(Path(os.environ['SCRATCH']+'/python/src/XtX').glob('_core*.so'))
spec=importlib.util.spec_from_file_location('_core',path)
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
assert len(list(Path('/proc/self/task').iterdir()))==1
assert core.max_threads()==4
pid=os.fork()
if pid==0:os._exit(int(core.max_threads()!=1))
assert os.waitpid(pid,0)[1]==0
assert core.max_threads()==4
os.sched_setaffinity(0,{0})
import numpy as np
import pandas as pd
from formulaic import model_matrix
from XtX import FormulaicMaterializer, _core
n=4194304
x=model_matrix("~0+x",pd.DataFrame({'x':np.ones(n)}),materializer=FormulaicMaterializer)
arg=(x._core_design(),None,None,None,None)
g=np.ones(n,dtype=np.int32); w=np.ones(n)
def alarm(*args):raise KeyboardInterrupt()
signal.signal(signal.SIGALRM,alarm)
print('mode,trial,delay_ms')
for trial in range(5):
    for mode in [0,4,8,14]:
        _core.min_chunk_rows(-10-mode)
        start=time.monotonic()
        signal.setitimer(signal.ITIMER_REAL,.003)
        try:
            _core.rows(1,arg,w,g,65536,1)
        except KeyboardInterrupt:
            print(mode,trial,round((time.monotonic()-start-.003)*1000,3),sep=',')
        else:raise AssertionError("missing signal")
        finally:signal.setitimer(signal.ITIMER_REAL,0)
