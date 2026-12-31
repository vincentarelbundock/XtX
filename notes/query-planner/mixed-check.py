"""Additional correctness checks for mixed-choices.py."""
import runpy
from pathlib import Path
import numpy as np
import pandas as pd
import mixed as m

probe=runpy.run_path(str(Path(__file__).with_name("mixed-choices.py")))
run=probe['run']
rng=np.random.default_rng(724)
print("formula,noise,cond,direct,rotation,ordered")
for f in ["x+y+g+h", "(x+y)*g", "0+g+g:x+g:y"]:
    for eps in [1.,1e-6,1e-9,1e-12]:
        x=rng.normal(size=5000)
        df=pd.DataFrame(dict(x=x,y=x+eps*rng.normal(size=len(x)),
                             g=rng.choice(list("abcd"),len(x)),h=rng.choice(list("abc"),len(x))))
        d=m.design_matrix("~ "+f,df)
        q,u=np.linalg.qr(np.asarray(d))
        truth=(q*q).sum(1)
        values=[m.XtX.quadratic_diagonal(d,factor=u),m.evaluate(d,u,1,'reduce'),run(d,u,1,'order')[0]]
        print(f,eps,'%.3g'%np.linalg.cond(u),*['%.3g'%np.max(abs(y-truth)) for y in values],sep=',')

# A finite triangular input can overflow in the orthogonal transformation.
d=m.design_matrix("~ x+g",pd.DataFrame(dict(x=[1.,2.,3.,4.],g=list("abab"))))
assert d.columns==['Intercept','x','g[T.b]']
u=np.array([[1.,0.,0.],[0.,1.,1.3e308],[0.,0.,1.3e308]])
# Scale x below one so even x*u[1,2] stays finite in direct substitution.
d=m.design_matrix("~ x+g",pd.DataFrame(dict(x=[.25,.5,.25,.5],g=list("abab"))))
direct=m.XtX.quadratic_diagonal(d,factor=u)
reduced=m.evaluate(d,u,1,'reduce')
print("extreme direct",direct,"reduced",reduced,file=m.sys.stderr)
# Test a fail-closed rule independent of the estimated condition number.
def guarded(d,u):
    y=m.evaluate(d,u,1,'reduce')
    if not np.isfinite(y).all():
        return m.XtX.quadratic_diagonal(d,factor=u)
    return y

np.testing.assert_array_equal(guarded(d,u),direct)
