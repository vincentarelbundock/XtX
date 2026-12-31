from pathlib import Path
import sys
import importlib.util as u
sys.meta_path[:] = [x for x in sys.meta_path if type(x).__module__ != '_xtx_editable_loader']
sys.path[:0] = ['base/src', 'base/tests']
from _frames import design_matrix
import pandas as pd, numpy as np
import XtX
spec=u.spec_from_file_location('alt._core',next(Path("uni").glob('_core*.so')))
alt=u.module_from_spec(spec)
spec.loader.exec_module(alt)
assert Path(XtX._core.__file__).is_relative_to(Path('base').resolve())
import csv, statistics, time
base=XtX._core
rng = np.random.default_rng(51027)
empty=np.empty((2,0),np.int32)
def design(name,n):
    if name=='dense':
        X=np.asfortranarray(rng.normal(size=(n,96)))
        return (n,96,[(0,96,[('n',0,X)])]),X
    data=pd.DataFrame({f'f{j}':pd.Categorical(rng.permutation(n)%32) for j in range(8)})
    for i in range(2):
        data[f'g{i}']=pd.Categorical(rng.permutation(n)%8)
    data['x']=rng.normal(size=n)
    data['y']=rng.normal(size=n)
    data['b']=data.x>0
    d=design_matrix('~'+name,data)
    assert d.structured
    return d._core_design().__reduce__()[1],np.asarray(d)

def exercise(name,n,test=False,spread=False):
    args,X=design(name,n)
    p=args[1]
    a=base.Design(*args)
    b=alt.Design(*args)
    G=X.T@X
    Y=np.asfortranarray(rng.normal(size=(n,3)))
    w=rng.random(n)
    col=np.arange(0,p-1,4,dtype=np.int32)
    pairs=np.array([col,col+1])
    if spread:
        pairs=np.unique(np.sort(rng.integers(p,size=(len(col),2)),axis=1),axis=0).T.astype(np.int32)
    for T in [1,4]:
        if test:
            for wt in (None,w):
                operand=(n,3,[(0,3,[('n',0,Y)])])
                u=base.cross(a,base.Design(*operand),wt,T)
                v=alt.cross(b,alt.Design(*operand),wt,T)
                np.testing.assert_allclose(u,v,rtol=2e-11,atol=1e-9)
                for response,pair in [(None,False),(Y,False),(Y,True)]:
                    x=base.gram(a,wt,response,T,pair)
                    y=alt.gram(b,wt,response,T,pair)
                    for u,v in zip(x,y) if pair else [(x,y)]:
                        np.testing.assert_allclose(u,v,rtol=2e-11,atol=1e-9)
            for k in [1,p,3*p]:
                pairs=np.unique(np.sort(rng.integers(p,size=(k,2)),axis=1),axis=0).T.astype(np.int32)
                for diag in [False,True]:
                    result=alt.gram_pairs(b,pairs,T,True,diag)
                    expected=G[tuple(pairs)]
                    if diag: expected=np.r_[G.diagonal(),expected]
                    np.testing.assert_allclose(result,expected,rtol=2e-11,atol=1e-9)
            continue
        def diag(): return base.gram_diag(a,None,T)
        def full(): return base.gram(a,None,None,T,False)
        def big(): return alt.gram(b,None,None,T,False)
        def d(): return alt.gram_pairs(b,empty,T,True,True)
        def joint(): return alt.gram_pairs(b,pairs,T,True,True)
        def paired(): return alt.gram_pairs(b,pairs,T,True,False)
        def old(): return base.gram_pairs(a,pairs,T,True)
        def separate(): return np.concatenate((diag(),old()))
        for f,g in [(full,big),(diag,d),(old,paired),(separate,joint)]:
            np.testing.assert_allclose(f(),g(),rtol=2e-11,atol=1e-9)
        calls=[full,big,diag,d,old,paired,separate,joint]
        times=[[] for _ in calls]
        for _ in range(16):
            for i in rng.permutation(len(calls)):
                start=time.perf_counter_ns()
                calls[i]()
                times[i].append((time.perf_counter_ns()-start)*1e-6)
        writer.writerow([name,n,p,T,'random' if spread else 'near',pairs.shape[1],*[round(statistics.median(ms),4) for ms in times]])
        sys.stdout.flush()

controls=['dense','x*f0','+'.join(f'f{j}' for j in range(8)),'x*g0*g1','x*b+g0+g1']
for name in controls+['x+y','g0:g1+f1:g0','C(g0,contr.sum)*x','g1*g0*f0','f0:b+x*b','g0:x+g0:y']:
    exercise(name,4103,True)
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['formula','rows','columns','workers','pattern','k','full','full_trial','diag','diag_trial','pairs','pairs_trial','separate','joint_trial'])
for name in controls:
    exercise(name,30003)
    exercise(name,30003,spread=True)
