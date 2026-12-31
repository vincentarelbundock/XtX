import numpy as np
import pandas as pd
from _frames import design_matrix
from XtX import _core
D=design_matrix("~x+f",pd.DataFrame(dict(x=np.arange(100),f=pd.Categorical(np.arange(100)%5))))
a=np.array([0,1,1],dtype=np.int32)
b=np.array([2,0],dtype=np.int32)
for w0 in (1.,np.inf,np.nan,1e280):
    w=np.ones(100)
    w[0]=w0
    prod=D[:,a].crossprod(D[:,b],weights=w)
    with np.errstate(invalid="ignore"):
        ref=np.asarray(D)[:,a].T @ (w[:,None]*np.asarray(D)[:,b])
    assert prod.shape==ref.shape
    np.testing.assert_allclose(prod,ref,equal_nan=True)
    if _core.safe_product(w):
        z=_core.rect(D._core_design(),a,b,w,1)
        np.testing.assert_allclose(z,ref)
    print(w0,"eligible",_core.safe_product(w))
for call in (lambda:D[:,[99]].crossprod(),lambda:_core.rect(D._core_design(),a,np.array([99],dtype=np.int32),None,1)):
    try:call()
    except (ValueError,IndexError) as e:print(type(e).__name__,e)
    else:raise AssertionError()
