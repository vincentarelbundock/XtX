import numpy as np
import pandas as pd
import XtX
from XtX import _plan
from _frames import design_matrix

for t in (1,4):
    XtX.options(threads=t)
    for n in (127,8193):
        df = pd.DataFrame(dict(f=pd.Categorical(np.arange(n)%16), x=np.arange(n)%7))
        for formula in ("~0+f","~x*f","~x"):
            d = design_matrix(formula, df)
            x = np.asarray(d)
            y = np.arange(n)%19
            z = np.stack([y+1, y%3],axis=1).astype(np.float64)
            w = np.where(np.arange(n)%3,1.,-2.)
            val = {-1:d,-2:w,0:y,1:z}
            ids = [10,-1,-2,20,0,0,21,1,0,22,1,0,30,0,1,31,1,1,32,1,1]
            ref = {10:x.T@(w[:,None]*x),20:x.T@(w*y),21:x.T@(w[:,None]*z),
                   30:y.T@(w*y),31:z.T@(w[:,None]*z)}
            ref[22],ref[32] = ref[21],ref[31]
            out = _plan.gram(ids,val.get,True)
            for i in ref:
                assert np.shape(out[i])==np.shape(ref[i])
                np.testing.assert_array_equal(out[i],ref[i])
            assert not np.shares_memory(out[21],out[22])
            assert not np.shares_memory(out[31],out[32])
            z[0,0]=np.inf
            assert _plan.gram(ids,val.get,True) is None
print("12 integer-vector, duplicate-reference and nonfinite checks passed")
