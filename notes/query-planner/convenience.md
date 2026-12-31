# Eager and fused diagonals (jx64)

## Reuse that already exists

Both hosts call the eager Gram diagonal helper for a projected diagonal when a panel or a copy from an existing Gram does not supply it. See [R execution](../../r/R/graph.R) and [Python execution](../../python/src/XtX/_graph.py). The helper also serves the Gram operator in both languages. Deleting it would require another eager route.

- [R](../../r/R/diagonals.R) and [Python](../../python/src/XtX/_diagonals.py) use the same structured C diagonal kernel with optional weights. Safe scales fold into weights. Generic row combinations and dense arrays have different storage and fallback rules. A full cross-product followed by extraction would restore quadratic output storage.
- [R joint prediction](../../r/R/design_eval.R) and [Python joint prediction](../../python/src/XtX/_plan.py) already use the optional prediction output of the dense and structured quadratic kernels. An additional prediction can share lookup work. Requiring a dummy coefficient vector for standalone quadratic forms would add work.
- The eager factor argument carries orientation, pivot and rank checks. A matrix product has no equivalent contract. Retain those checks and the public functions.

## A concrete obstacle to using one quadratic algorithm

The following probes both returned six ones from the structured helper and six zeros from each of the written products, including fusion. The first two columns are ones. The exact skew terms cancel. In a left product, adding one to a magnitude of 10^16 loses it before the final dot product. The structured helper combines opposite coefficients first. Replacing one with the other changes an observable result even with finite inputs.

~~~r
library(XtX)
D <- design_matrix(~x*g, data.frame(x=rep(1,6), g=factor(rep(c("a","b"),3))))
V <- matrix(0,ncol(D),ncol(D))
V[1,1] <- 1
V[1,2] <- 1e16
V[2,1] <- -1e16
quadratic_diagonal(D,V)
diag((D %*% V) %*% t(D))
design_fuse({diag((D %*% V) %*% t(D))})
~~~

Run Python from the repository root with PYTHONPATH=python/tests.

~~~python
from _frames import design_matrix
import numpy as np
import pandas as pd
import XtX
d = design_matrix("~x*g", pd.DataFrame(dict(x=np.ones(6), g=list("ababab"))))
v = np.zeros((d.p,d.p))
v[0,0], v[0,1], v[1,0] = 1., 1e16, -1e16
print(XtX.quadratic_diagonal(d,v))
print(np.diag((d @ v) @ d.T))
with XtX.design_fuse() as f:
    print(f.compute(np.diag((d @ v) @ d.T)))
~~~

## What can be consolidated

Four sites repeat the decision about a sparse row calculation for symmetric V. See R primitives.R and design_eval.R and Python _design.py and _plan.py. A common predicate can own the symmetry and sparsity decision once the design and V are eligible. Preserve short circuiting so small dense cases do not gain a scan of V. Keep scale folding, b validation and retry behavior with their callers. In Python, predict already checks both operands before _predict checks them again. Verify every recursive entry and whether a folded operand changes before removing repeated scans. No public deprecation follows from this audit.
