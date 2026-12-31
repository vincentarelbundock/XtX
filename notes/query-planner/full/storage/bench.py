from pathlib import Path
import time,ctypes,sys,hashlib
import numpy as np, XtX
from XtX import _core
assert Path(_core.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
peak=ctypes.c_size_t.in_dll(ctypes.CDLL(_core.__file__),"xtx_probe_peak")
rng=np.random.default_rng(54)
print("kind,n,p,t,w,bytes,median_ms,digest",flush=True)
for n,p in [(16,1024),(257,256),(2048,128),(8199,256),(32003,64)]:
    x=np.asfortranarray(rng.standard_normal((n,p)))
    f=dict(names=['f'+str(i) for i in range(16)],codes=np.arange(n)%16,positions=list(range(16)))
    a=dict(names=['x'+str(i) for i in range(p)],values=list(x.T))
    for kind,blocks in [('matrix',[a]),('columns',[dict(names=[name],values=[v]) for name,v in zip(a['names'],a['values'])]),('mixed',[a,f]),('factor',[f])]:
        d=XtX.from_blocks(blocks,n=n)
        assert d.structured
        ds=d._core_design()
        for t in (1,4) if n>2048 else (1,):
            for weighted in (0,1):
                w=rng.standard_normal(n) if weighted else None
                peak.value=0
                out=_core.gram(ds,w,None,t,())
                mem=peak.value
                digest=hashlib.sha256(out.tobytes()).hexdigest()
                X=np.asarray(d)
                np.testing.assert_allclose(out,X.T@(w[:,None]*X if weighted else X),atol=1e-9,rtol=1e-10)
                vals=[]
                for i in range(7):
                    t0=time.perf_counter_ns()
                    _core.gram(ds,w,None,t,())
                    vals.append((time.perf_counter_ns()-t0)*1e-6)
                print(kind,n,p,t,weighted,mem,round(np.median(vals),6),digest,sep=',',flush=True)
