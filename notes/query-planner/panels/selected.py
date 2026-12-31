import os,sys,ctypes,time,csv,random
from statistics import median
import numpy as np
from XtX import _core
from XtX._rows import dense_core
rss=ctypes.CDLL(os.environ['SCRATCH']+'/rss.so')
write=csv.writer(sys.stdout,lineterminator="\n").writerow
write("n,k,sources,workers,weighted,mode,wall_ms,cpu_ms,peak_MiB,delta_MiB,max_diff,same".split(","))
rng=np.random.default_rng(864)
random.seed(864)
for n in (1,8,64):
    for k in (4095,32767,65534,65535,65536,65537,131071):
        for p in ([8,k] if k in (65535,65536) and n==8 else [k]):
            X=np.asfortranarray(rng.normal(size=(n,p)))
            d=dense_core(X)
            left=np.arange(k,dtype=np.int32)%p
            right=np.array([0],dtype=np.int32)
            spec=(d,None,None,None,left)
            for t in ([1,2] if n>1 else [1]):
                for w in ([None,rng.normal(size=n)] if n==8 and k in (65535,65536) else [None]):
                    def call():return _core.gram_sel(spec,None,w,None,1,t,right).ravel()
                    ref=(X.T@(X[:,0] if w is None else X[:,0]*w))[left]
                    os.environ["SELECT_MODE"]="0"
                    first=call()
                    stats={}
                    os.environ['SELECT_LOG']='1'
                    for mode in range(3):
                        os.environ['SELECT_MODE']=str(mode)
                        rss.begin_rss()
                        z=call()
                        mem=(ctypes.c_double*2)()
                        rss.end_rss(mem)
                        np.testing.assert_allclose(z,ref,atol=1e-10,rtol=1e-10)
                        stats[mode]=(*mem,np.max(abs(z-first)),np.array_equal(z,first))
                    del os.environ['SELECT_LOG']
                    times={k:[] for k in range(3)}
                    for rep in range(5):
                        for mode in random.sample(range(3),3):
                            os.environ['SELECT_MODE']=str(mode)
                            cpu=time.process_time_ns()
                            start=time.perf_counter_ns()
                            result=call()
                            times[mode].append(((time.perf_counter_ns()-start)/1e6,(time.process_time_ns()-cpu)/1e6))
                            assert np.max(abs(result-first))==stats[mode][2]
                    for mode in range(3):
                        wall,cpu=map(median,zip(*times[mode]))
                        peak,delta,diff,same=stats[mode]
                        write((n,k,p,t,int(w is not None),mode,round(wall,4),round(cpu,4),round(peak,3),round(delta,3),diff,int(same)))
                    sys.stdout.flush()
