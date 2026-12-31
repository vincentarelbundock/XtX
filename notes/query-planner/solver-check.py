"""Small numerical probes of blocked prediction standard deviations, with unit residual scale."""
import csv
import numpy as np
from scipy.linalg import solve_triangular, cholesky

def blocked(X, G):
    L = cholesky(G, lower=True)
    out = np.empty(len(X))
    for first in range(0, len(X), 17):
        panel = X[first:first+17]
        z = solve_triangular(L, panel.T, lower=True)
        out[first:first+len(panel)] = np.linalg.norm(z, axis=0)
    return out

def inverse(X,G):
    v = np.diag(X @ np.linalg.inv(G) @ X.T)
    with np.errstate(invalid="ignore"):
        return np.sqrt(v)

rng = np.random.default_rng(807)
a = rng.standard_normal((127, 5))
rows = []
for eps in [1., 1e-4, 1e-6, 1e-7, 1e-8, 1e-9, 0.]:
    X = a.copy()
    X[:,-1] = X[:,0] + eps*a[:,-1]
    rank = np.linalg.matrix_rank(X)
    G = X.T @ X
    q, _ = np.linalg.qr(X,mode="reduced")
    reference = np.linalg.norm(q,axis=1) if rank == X.shape[1] else None
    for method in [blocked, inverse]:
        error, status = '', 'ok'
        try:
            z = method(X,G)
            if not np.isfinite(z).all():
                status='nonfinite result'
            elif reference is not None:
                error = np.max(np.abs(z-reference))
        except np.linalg.LinAlgError:
            status = 'factorization failed'
        rows.append((eps,rank,np.linalg.cond(X),method.__name__,status,error))
with open('solver-check.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['eps','rank','condition_X','method','status','max_abs_error_vs_qr'])
    w.writerows(rows)
