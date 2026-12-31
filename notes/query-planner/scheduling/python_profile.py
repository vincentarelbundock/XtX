import os,sys,ctypes,time,csv,random
from statistics import median
import numpy as np
import pandas as pd
from formulaic import model_matrix
from XtX import _core, FormulaicMaterializer
probe=_core.min_chunk_rows
rss=ctypes.CDLL(os.environ["SCRATCH"]+"/rss.so")
write=csv.writer(sys.stdout,lineterminator="\n").writerow
write("op,n,mode,workers,chosen,batch,wall_us,cpu_us,peak_MiB,delta_MiB,absdiff,polls,max_poll_ms".split(","))
rng=np.random.default_rng(109)
random.seed(109)
def design(f):
    x=model_matrix(f,d,materializer=FormulaicMaterializer)
    return (x._core_design(),None,None,None,None)
def run(name,op,x,a,group=None):
    def call(t): return _core.rows(op,x,a,group,8,t)
    probe(-10)
    ref=call(1)
    jobs=[(0,1),*((i,4) for i in range(4))]
    times={j:[] for j in jobs}
    settings={}
    for rep in range(5):
        random.shuffle(jobs)
        for m,t in jobs:
            probe(-10-m)
            start=time.perf_counter_ns()
            z=call(t)
            warm=time.perf_counter_ns()-start
            gap=probe(-3);polls=int(probe(-4));choice=int(probe(-2))
            np.testing.assert_array_equal(z,call(t))
            np.testing.assert_allclose(z,ref,atol=1e-9,rtol=1e-9)
            if not rep:
                rss.begin_rss()
                out=call(t)
                mem=(ctypes.c_double*2)()
                rss.end_rss(mem)
                settings[m,t]=(choice,*mem,np.max(abs(z-ref)),polls)
            k=max(1,min(300,int(2e6/warm)))
            cpu=time.process_time_ns()
            start=time.perf_counter_ns()
            for _ in range(k): call(t)
            times[m,t].append((k,(time.perf_counter_ns()-start)/k/1000,(time.process_time_ns()-cpu)/1000,gap))
    for m,t in sorted(jobs):
        choice,peak,delta,diff,polls=settings[m,t]
        k,wall,cpu,gap=zip(*times[m,t])
        write((name,n,m,t,choice,sum(k),round(median(wall),3),round(sum(cpu)/sum(k),3),round(peak,3),round(delta,3),diff,polls,round(max(gap),3)))
for n in (128,512,2048,8192,16384,65536,262144):
    d=pd.DataFrame(dict(x=rng.normal(size=n),i=rng.integers(1,9,n),b=rng.random(n)<.5,g=pd.Categorical(rng.integers(0,16,n))))
    x=design("~0+x");a=design("~x*i+b");b=design("~x*g+i+b")
    c=(b[0],rng.random(n),b[0],rng.random(n),None)
    y=np.asfortranarray(rng.normal(size=(n,3)))
    h=rng.integers(1,9,n,dtype=np.int32)
    for label,arg in zip(("narrow","dense","factor","two"),(x,a,b,c)): run(label,6,arg,None)
    run("group_rhs",1,b,y,h)
    run("gram",2,b,None)
