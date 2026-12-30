from common import *
import math, scipy.linalg, scipy.stats, copy, pickle
rng = np.random.default_rng(1); n = 500
d = pd.DataFrame(dict(y=rng.normal(size=n), x=rng.normal(size=n), z=rng.normal(size=n), f=rng.choice(list("abcd"), n), w=rng.uniform(size=n)))
M = model_matrix("~ x + z + f", d, materializer=XtX.FormulaicMaterializer)
M = getattr(M, "__wrapped__", M)
y, w = d.y.to_numpy(), d.w.to_numpy(); beta = np.full(M.shape[1], .1); V = np.eye(M.shape[1])
g = XtX.design_groups(M, d["f"])
from XtX import *
env = {**globals()}
# The 78 expressions of r-review's t6.R, in the same order, in NumPy's words.
E = """M.T @ M; M.T @ y; M.crossprod(weights=w); (w * M).T @ y; M @ beta; M.sum(axis=0); M.mean(axis=0); M.sum(axis=1); M.mean(axis=1)
M.T @ np.asarray(M); M.T @ y; qr(M).rank; qr(M).coef(y); qr(M).fitted(y); quadratic_diagonal(M, V); gram_diagonal(M); gram_operator(M).mult(beta)
design_finite(M); g.T @ M; design_statistic(M, "mean", by=g); design_statistic(y, "nobs", by=g); g @ design_statistic(y, "mean", by=g).values; g.T @ np.asarray(M)
design_reduce(M, lambda X, y: dict(a=X.T @ X, b=X.T @ y), y); design_reduce(M, lambda X: X.T @ X); design_reduce(M, lambda X: X.crossprod())
np.asarray(M); M[:10, :]; M[:, [1, 2]].T @ M[:, [1, 2]]; np.linalg.inv(M.T @ M); np.linalg.cholesky(M.T @ M); np.diag(M.T @ M); design_sweep(M, M.T @ M); M.tocsc(); np.array(M)
M.crossprod(by=d.f); M[:, 1]; np.column_stack([M, y]); M.shape; M - M; M.names; (M @ beta).sum(); (M @ beta).max(); np.round(M.T @ M, 2); (M.T @ M)[1, 1]; (M.T @ M) @ beta
np.outer(M.sum(axis=0), M.sum(axis=0)); np.asarray(M) - M.mean(axis=0); np.linalg.eigvalsh(M.T @ M); np.linalg.det(M.T @ M); dict(zip(M.names, M.sum(axis=0))); (M.T @ M).shape; (M.T @ M).shape[0]; len(M.sum(axis=0))
isinstance(M.T @ M, np.ndarray); M.sum(axis=0)[::-1]; float(M.sum(axis=0)[1]); M.sum(axis=0).ravel(); np.vstack([M.sum(axis=0), M.mean(axis=0)]); np.maximum(M.sum(axis=0), 0); np.where(M.sum(axis=0) > 0, 1, 0); np.apply_along_axis(np.sum, 1, M.T @ M)
np.var(M @ beta); np.quantile(M @ beta, [.1, .5]); np.allclose(M.T @ M, M.T @ M); np.array_equal(M.T @ M, M.T @ M); bool((M @ beta).sum() > 0) is True; (M.T @ M).astype(float); np.abs(M.T @ M).max(); (M.T @ M) == (M.T @ M).T; np.linalg.cond(M.T @ M); np.squeeze((M.T @ y)[:, None])
"%f" % (M @ beta).sum(); str((M @ beta).sum()); 1 if (M @ beta).sum() > 0 else 2; list(range((M.T @ M).shape[0])); np.array([(M @ beta).sum() for i in range(2)]); dict(a=(M @ beta).sum(), b=1)"""
E = [e.strip() for line in E.split("\n") for e in line.split(";") if e.strip()]
print("The 78 of R in Python"); compare(E, env)
# What a Python user writes besides: methods and attributes of an array, builtins, SciPy, pandas.
P = """(M.T @ M).copy(); (M.T @ M).dtype; (M.T @ M).size; (M.T @ y).tolist(); (M @ beta).sum().item(); (M @ beta).std(); (M @ beta).var(); (M @ beta).argmax(); (M.T @ M).trace(); (M.T @ M).diagonal(); (M.T @ y).reshape(-1, 1); (M.T @ M).dot(beta); (M.T @ M).ravel(); (M.T @ y).max(); (M.T @ y).min(); (M @ beta).round(3); (M @ beta).any(); (M.T @ M).all(); (M.T @ y).cumsum(); (M.T @ y).clip(0); (M.T @ M).flat[0]; (M.T @ M).flags.writeable
math.sqrt((M @ beta).sum() ** 2); f"{(M @ beta).sum():.3f}"; round(float((M @ beta).sum()), 2); round((M @ beta).sum(), 2); int((M @ beta).sum()); abs((M @ beta).sum()); max(M.T @ y); min(M.T @ y); sum(M.T @ y); sorted(M.T @ y); list(M.T @ y); [float(v) for v in M.T @ y]; any(v > 0 for v in M.T @ y); tuple((M.T @ M)[0]); isinstance((M @ beta).sum(), float); np.isscalar((M @ beta).sum()); (M @ beta).sum() is None; not (M @ beta).sum(); (M @ beta).sum() > 0 and True; -(M.T @ y); +(M.T @ y); (M.T @ y) // 1; (M.T @ y) % 2; divmod(M.T @ y, 2)[0]; 1 / (M.T @ y); 2 ** (M.T @ y / 100); (M.T @ y > 0) & (M.T @ y < 5); ~(M.T @ y > 0); (M.T @ y)[(M.T @ y) > 0]; (M.T @ y)[1:3]; (M.T @ M)[np.ix_([0, 1], [0, 1])]; (M.T @ M)[..., None].shape; np.newaxis is None; (M.T @ M).T.shape
scipy.linalg.solve(M.T @ M, M.T @ y); scipy.linalg.cho_solve(scipy.linalg.cho_factor(M.T @ M), M.T @ y); np.linalg.lstsq(M.T @ M, M.T @ y, rcond=None)[0]; np.linalg.slogdet(M.T @ M)[1]; np.linalg.solve(M.T @ M, M.T @ y); scipy.stats.norm.cdf(M.T @ y); pd.Series(M.T @ y); pd.DataFrame(M.T @ M); pd.Series(M.T @ y, index=M.names); np.einsum("ij,jk->ik", M.T @ M, V); np.sum(M @ beta); np.mean(M @ beta); np.dot(M.T @ M, beta); np.trace(M.T @ M); np.concatenate([M.T @ y, M.T @ y]); np.isnan(M.T @ y).any(); np.isfinite(M.T @ M).all(); np.sqrt(np.diag(np.linalg.inv(M.T @ M))); np.sqrt(np.diagonal(np.linalg.inv(M.T @ M))); np.testing.assert_allclose(M.T @ M, M.T @ M); np.shape(M.T @ M); np.ndim(M.T @ M); np.size(M.T @ M); np.asarray(M.T @ M).sum(); np.array_equal(M.T @ M, M.T @ M) is True; np.iscomplexobj(M.T @ M); np.zeros_like(M.T @ M); np.linalg.norm(M.T @ y); np.linalg.matrix_rank(M.T @ M); np.linalg.eigh(M.T @ M)[0]; np.linalg.eigh(M.T @ M).eigenvalues; np.linalg.qr(M.T @ M)[1]; M.T @ (M @ beta); (y - M @ beta).std(); np.add.reduce(M @ beta); np.average(M @ beta, weights=w); np.cov(M @ beta); np.median(M @ beta); np.histogram(M @ beta, 5)[0]; copy.copy(M.T @ y); copy.deepcopy(M.T @ y); (M.T @ M).__class__ is np.ndarray; hasattr(M.T @ M, "shape"); np.block([[M.T @ M, (M.T @ y)[:, None]], [(M.T @ y)[None, :], np.eye(1)]]); np.append(M.T @ y, 1); np.r_[M.T @ y, 1]; np.tril(M.T @ M); np.isclose(M.T @ y, 0); np.multiply.outer(M.T @ y, M.T @ y); (M.T @ y) @ (M.T @ y); beta @ (M.T @ M) @ beta; sum((y - M @ beta) ** 2)"""
P = [e.strip() for line in P.split("\n") for e in line.split(";") if e.strip()]
print("What a Python user also writes"); compare(P, env)
