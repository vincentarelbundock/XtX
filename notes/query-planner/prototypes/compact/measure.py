from pathlib import Path
import sys
import importlib.util as u
sys.meta_path[:] = [x for x in sys.meta_path if type(x).__module__ != '_xtx_editable_loader']
sys.path[:0] = ['base/src', 'base/tests']
from _frames import design_matrix
import pandas as pd, numpy as np
import XtX
spec=u.spec_from_file_location('alt._core',next(Path("obj").glob('_core*.so')))
alt=u.module_from_spec(spec)
spec.loader.exec_module(alt)
assert Path(XtX._core.__file__).is_relative_to(Path('base').resolve())

import time, statistics, csv
rng = np.random.default_rng(9183)
base = XtX._core

def sample(n, levels, formula):
    data = pd.DataFrame({'x':rng.normal(size=n),'y':rng.normal(size=n)})
    for name, size in zip('fgh',levels):
        a = np.arange(n) % size
        rng.shuffle(a)
        data[name] = pd.Categorical(a)
    return design_matrix(formula, data)

def exact(a,b):
    assert (a is None) == (b is None)
    if a is not None:
        assert a.tobytes() == b.tobytes()

def run(d, verify=False):
    ref = d._core_design()
    opt = alt.Design(*ref.__reduce__()[1])
    V = rng.normal(size=(d.p,d.p))
    V = np.asfortranarray(V+V.T)
    def calls(T,V=V,b=None):
        return [lambda: base.contract_predict(ref,b,V,base.TABLE_CAP,T),
                lambda: alt.contract_predict(opt,b,V,base.TABLE_CAP,T),
                lambda: base.rows(3,(ref,None,None,None,None),V,None,1,T)]
    if verify:
        X = np.asarray(d)
        b = rng.normal(size=d.p)
        for M in (V, np.asfortranarray(rng.normal(size=V.shape))):
            for T in (1,4):
                for beta in (None,b):
                    old,new,_ = calls(T,M,beta)
                    xb,q = old()
                    fit,test = new()
                    exact(q,test)
                    exact(xb,fit)
                    np.testing.assert_allclose(test, np.sum((X@M)*X,axis=1),rtol=1e-11,atol=1e-11)
        return
    for T in (1,4):
        fn = calls(T)
        q0,q1,row = fn[0]()[1],fn[1]()[1],fn[2]()
        exact(q0,q1)
        np.testing.assert_allclose(q1,row,rtol=1e-11,atol=1e-11)
        elapsed = [[],[],[]]
        for rep in range(18):
            for index in rng.permutation(3):
                start = time.perf_counter_ns()
                fn[index]()
                elapsed[index].append((time.perf_counter_ns()-start)/1e6)
        med = [statistics.median(a) for a in elapsed]
        writer.writerow([formula,d.n,d.p,T,base.contract_quad_sparse(ref),*(round(a,4) for a in med),round(med[0]/med[1],3)])
        sys.stdout.flush()

for n in (103,4103):
    for formula in ('~x*f','~x*f*g','~f:g+g:h','~g:h+h:f+f:g','~f+g+x+y','~f:x+f:y','~x+y','~C(f,contr.sum)*x'):
        run(sample(n,(7,5,4),formula),verify=True)
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['formula','n','p','workers','row_gate','baseline_ms','compact_ms','rows_ms','speedup'])
for n,levels,formula in [
    (4096,(64,),'~x*f'), (4096,(256,),'~x*f'), (4096,(512,),'~x*f'),
    (70003,(512,),'~x*f'),(400000,(256,),'~x*f'),(400000,(512,),'~x*f'),
    (70003,(16,12),'~x*f*g'), (70003,(16,12,12),'~f:g+g:h'),
    (70003,(128,128),'~f+g+x+y'),(70003,(),'~x+y')
]:
    run(sample(n,levels,formula))

# Randomized factor combinations with multiple numeric columns per term.
rng = np.random.default_rng(9183)
for j in range(80):
    spec=[]
    n = rng.integers(8,4096)
    levels = rng.integers(2,7,3)
    codes = [rng.integers(1,k+1,n,dtype=np.int32) for k in levels]
    p=0
    for i in range(4):
        vars_ = rng.permutation(3)[:rng.integers(1,4)]
        term=[]
        width=1
        for k in vars_:
            count=int(levels[k])
            term.append(('f',int(k),codes[k],(np.arange(count,dtype=np.int32),count)))
            width*=count
        m = int(rng.integers(1,4))
        term.append(('n',int(i+3),np.asfortranarray(rng.normal(size=(n,m)))))
        spec.append((p,width*m,term))
        p += width*m
    A = base.Design(n,p,spec)
    C = alt.Design(n,p,spec)
    V = np.asfortranarray(rng.normal(size=(p,p)))
    for T in (1,4):
        ref = base.contract_predict(A,None,V,base.TABLE_CAP,T)
        cand = alt.contract_predict(C,None,V,base.TABLE_CAP,T)
        exact(ref[1],cand[1])
