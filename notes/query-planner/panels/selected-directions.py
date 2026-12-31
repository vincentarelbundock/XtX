import os,sys,csv,random,time
import numpy as np
from XtX import _core
from XtX._rows import dense_core
from statistics import median
write=csv.writer(sys.stdout,lineterminator="\n").writerow
write('n,na,nb,workers,current_ms,uncapped_ms,ordered_ms,max_diff'.split(','))
rng=np.random.default_rng(913)
random.seed(913)
for n in [8,32]:
    X=np.asfortranarray(rng.normal(size=(n,65536)))
    D=dense_core(X)
    for cols in [65536,65537]:
        for width in [1,2,8,32]:
            for na,nb in [(width,cols-width),(cols-width,width)]:
                a=np.arange(na,dtype=np.int32)
                b=np.arange(nb,dtype=np.int32)
                spec=(D,None,None,None,a)
                ref=X[:,:na].T@X[:,:nb]
                for t in [1,2]:
                    def call(mode):
                        os.environ['SELECT_MODE']=str(mode)
                        start=time.perf_counter_ns()
                        z=_core.gram_sel(spec,None,None,None,1,t,b).T
                        return z,(time.perf_counter_ns()-start)/1e6
                    diff=0
                    for mode in range(3):
                        z=call(mode)[0]
                        assert np.allclose(z,ref,atol=1e-10,rtol=1e-10)
                        diff=max(diff,np.max(abs(z-ref)))
                    elapsed=[[] for _ in range(3)]
                    for _ in range(5):
                        for mode in random.sample(range(3),3):
                            elapsed[mode].append(call(mode)[1])
                    write((n,na,nb,t,*(round(median(v),4) for v in elapsed),diff))
                    sys.stdout.flush()
