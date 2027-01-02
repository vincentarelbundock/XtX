import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX
from XtX import design_prepare

XtX.options(threads=1)


def sums(X, b, u, w):
    z = X @ b
    return dict(g=X.T @ (u + z), H=X.T @ ((w + z)[:, None] * X))


d = pd.DataFrame(dict(f=pd.Categorical(list('aaabbb')), x=[1-2.**-27, 1., 1., 1., 1., 1.]))
X = model_matrix('~ 0 + f + x', d, materializer=XtX.FormulaicMaterializer)
step = design_prepare(sums, X, rows=('u','w'))
b = np.zeros(3)
t = np.finfo(float).max
samples = {'unit': [1e16,1.,-1e16], 'extreme': [t,t,-t], 'tiny': [2.**-1074,0.,0.], 'product': [1+2.**-27,-1.,0.]}
for key, vals in samples.items():
    u = np.array(vals+[0.,0.,0.])
    i = 2 if key == 'product' else 0
    try:
        r = step(b=b,u=u,w=u)
        g = step(b=b,u=u,w=np.ones(6),outputs='g')['g']
        h = step(b=b,u=u,w=u,outputs='H')['H']
        print('Python',key,r['g'][i],r['H'][0,i],g[i],h[0,i],sep='\t')
    except ValueError:
        print('Python',key,'error','error','error','error',sep='\t')
