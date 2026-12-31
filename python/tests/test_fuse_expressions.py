"""A block of design_fuse() gives the results of the same expressions alone.

The expressions are those that users write on designs, products and arrays. A block keeps an operation without computing
it, so it must behave as the array that it stands for: its methods, its attributes, and what NumPy and SciPy do to it.
"""

import copy
import math
import warnings

import numpy as np
import pytest

import XtX

pd = pytest.importorskip("pandas")
scipy = pytest.importorskip("scipy")
import scipy.linalg  # noqa: E402
import scipy.stats  # noqa: E402

model_matrix = pytest.importorskip("formulaic").model_matrix

# The expressions, separated by semicolons. Not here, because a block answers otherwise: questions about the type of a
# result, isinstance(x, np.ndarray), x.__class__, np.isscalar(x), and the identity of a truth value, x is True.
EXPRESSIONS = """
M.T @ M; M.T @ y; M.crossprod(weights=w); (w * M).T @ y; M @ beta; M.sum(axis=0); M.mean(axis=0); M.sum(axis=1);
M.mean(axis=1); M.T @ np.asarray(M); qr(M).rank; qr(M).coef(y); qr(M).fitted(y); quadratic_diagonal(M, V);
gram_diagonal(M); gram_operator(M).mult(beta); design_finite(M); g.T @ M; design_statistic(M, "mean", by=g);
design_statistic(y, "nobs", by=g); g @ design_statistic(M, "mean", by=g).values; g.T @ np.asarray(M);
design_reduce(M, lambda X, y: dict(a=X.T @ X, b=X.T @ y), y); design_reduce(M, lambda X: X.T @ X);
design_reduce(M, lambda X: X.crossprod()); np.asarray(M); M[:10, :]; M[:, [1, 2]].T @ M[:, [1, 2]];
np.linalg.inv(M.T @ M); np.linalg.cholesky(M.T @ M); np.diag(M.T @ M); design_sweep(M, M.mean(axis=0)); M.to_sparse();
np.array(M); M.crossprod(by=d.f); M[:, 1]; np.column_stack([M, y]); M.shape; M - M; (M @ beta).sum();
(M @ beta).max(); np.round(M.T @ M, 2); (M.T @ M)[1, 1]; (M.T @ M) @ beta; np.outer(M.sum(axis=0), M.sum(axis=0));
np.asarray(M) - M.mean(axis=0); np.linalg.eigvalsh(M.T @ M); np.linalg.det(M.T @ M);
dict(zip("abcdef", M.sum(axis=0))); (M.T @ M).shape; (M.T @ M).shape[0]; len(M.sum(axis=0)); M.sum(axis=0)[::-1];
float(M.sum(axis=0)[1]); M.sum(axis=0).ravel(); np.vstack([M.sum(axis=0), M.mean(axis=0)]);
np.maximum(M.sum(axis=0), 0); np.where(M.sum(axis=0) > 0, 1, 0); np.apply_along_axis(np.sum, 1, M.T @ M);
np.var(M @ beta); np.quantile(M @ beta, [.1, .5]); np.allclose(M.T @ M, M.T @ M); np.array_equal(M.T @ M, M.T @ M);
bool((M @ beta).sum() > 0) is True; (M.T @ M).astype(float); np.abs(M.T @ M).max(); (M.T @ M) == (M.T @ M).T;
np.linalg.cond(M.T @ M); np.squeeze((M.T @ y)[:, None]); "%f" % (M @ beta).sum(); str((M @ beta).sum());
1 if (M @ beta).sum() > 0 else 2; list(range((M.T @ M).shape[0])); np.array([(M @ beta).sum() for i in range(2)]);
dict(a=(M @ beta).sum(), b=1); (M.T @ M).copy(); (M.T @ M).dtype; (M.T @ M).size; (M.T @ y).tolist();
(M @ beta).sum().item(); (M @ beta).std(); (M @ beta).var(); (M @ beta).argmax(); (M.T @ M).trace();
(M.T @ M).diagonal(); (M.T @ y).reshape(-1, 1); (M.T @ M).dot(beta); (M.T @ M).ravel(); (M.T @ y).max();
(M.T @ y).min(); (M @ beta).round(3); (M @ beta).any(); (M.T @ M).all(); (M.T @ y).cumsum(); (M.T @ y).clip(0);
(M.T @ M).flat[0]; (M.T @ M).flags.writeable; math.sqrt((M @ beta).sum() ** 2); f"{(M @ beta).sum():.3f}";
round(float((M @ beta).sum()), 2); round((M @ beta).sum(), 2); int((M @ beta).sum()); abs((M @ beta).sum());
max(M.T @ y); min(M.T @ y); sum(M.T @ y); sorted(M.T @ y); list(M.T @ y); [float(v) for v in M.T @ y];
any(v > 0 for v in M.T @ y); tuple((M.T @ M)[0]); (M @ beta).sum() is None; not (M @ beta).sum();
(M @ beta).sum() > 0 and True; -(M.T @ y); +(M.T @ y); (M.T @ y) // 1; (M.T @ y) % 2; divmod(M.T @ y, 2)[0];
1 / (M.T @ y); 2 ** (M.T @ y / 100); (M.T @ y > 0) & (M.T @ y < 5); ~(M.T @ y > 0); (M.T @ y)[(M.T @ y) > 0];
(M.T @ y)[1:3]; (M.T @ M)[np.ix_([0, 1], [0, 1])]; (M.T @ M)[..., None].shape; np.newaxis is None; (M.T @ M).T.shape;
scipy.linalg.solve(M.T @ M, M.T @ y); scipy.linalg.cho_solve(scipy.linalg.cho_factor(M.T @ M), M.T @ y);
np.linalg.lstsq(M.T @ M, M.T @ y, rcond=None)[0]; np.linalg.slogdet(M.T @ M)[1]; np.linalg.solve(M.T @ M, M.T @ y);
scipy.stats.norm.cdf(M.T @ y); pd.Series(M.T @ y); pd.DataFrame(M.T @ M); pd.Series(M.T @ y, index=list("abcdef"));
np.einsum("ij,jk->ik", M.T @ M, V); np.sum(M @ beta); np.mean(M @ beta); np.dot(M.T @ M, beta); np.trace(M.T @ M);
np.concatenate([M.T @ y, M.T @ y]); np.isnan(M.T @ y).any(); np.isfinite(M.T @ M).all();
np.sqrt(np.diag(np.linalg.inv(M.T @ M))); np.sqrt(np.diagonal(np.linalg.inv(M.T @ M)));
np.testing.assert_allclose(M.T @ M, M.T @ M); np.shape(M.T @ M); np.ndim(M.T @ M); np.size(M.T @ M);
np.asarray(M.T @ M).sum(); np.iscomplexobj(M.T @ M); np.zeros_like(M.T @ M); np.linalg.norm(M.T @ y);
np.linalg.matrix_rank(M.T @ M); np.linalg.eigh(M.T @ M)[0]; np.linalg.eigh(M.T @ M).eigenvalues;
np.linalg.qr(M.T @ M)[1]; M.T @ (M @ beta); (y - M @ beta).std(); np.add.reduce(M @ beta);
np.average(M @ beta, weights=w); np.cov(M @ beta); np.median(M @ beta); np.histogram(M @ beta, 5)[0];
hasattr(M.T @ M, "shape"); np.block([[M.T @ M, (M.T @ y)[:, None]], [(M.T @ y)[None, :], np.eye(1)]]);
np.append(M.T @ y, 1); np.r_[M.T @ y, 1]; np.tril(M.T @ M); np.isclose(M.T @ y, 0);
np.multiply.outer(M.T @ y, M.T @ y); (M.T @ y) @ (M.T @ y); beta @ (M.T @ M) @ beta; sum((y - M @ beta) ** 2)
"""
EXPRESSIONS = [e.strip() for line in EXPRESSIONS.splitlines() for e in line.split(";") if e.strip()]


@pytest.fixture(scope="module")
def names():
    rng = np.random.default_rng(1)
    n = 500
    x, y, z = rng.normal(size=(3, n))
    d = pd.DataFrame(dict(y=y, x=x, z=z, f=rng.choice(list("abcd"), n), w=rng.uniform(size=n)))
    M = model_matrix("~ x + z + f", d, materializer=XtX.FormulaicMaterializer).__wrapped__
    p = M.shape[1]
    return {**vars(XtX), "math": math, "np": np, "pd": pd, "scipy": scipy, "d": d, "M": M, "y": d.y.to_numpy(),
            "w": d.w.to_numpy(), "beta": np.full(p, 0.1), "V": np.eye(p), "g": XtX.design_groups(M, d["f"])}


def _plain(v):
    if isinstance(v, (XtX.Design, XtX.DesignColumns, XtX.DesignCombination)):
        return np.asarray(v)
    if isinstance(v, XtX.GroupStatistics):
        return np.asarray(v.values)
    return v.toarray() if hasattr(v, "toarray") else v


def _same(a, b):
    a, b = _plain(a), _plain(b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, (np.ndarray, np.generic, pd.Series, pd.DataFrame)):
        x, y = np.asarray(a), np.asarray(b)
        if isinstance(a, (pd.Series, pd.DataFrame)) and type(a) is not type(b) or x.shape != y.shape:
            return False
        return bool((x == y).all()) if x.dtype.kind in "OUS" else np.allclose(x, y, 1e-9, 1e-9, equal_nan=True)
    return type(a) is type(b) and a == b


@pytest.mark.parametrize("expression", EXPRESSIONS)
def test_same_value_in_a_block(names, expression):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = eval(expression, names)
        with XtX.design_fuse() as out:
            out.output(value=eval(expression, names))
    value = out["value"]
    # The tiled reduction and NumPy sum in different orders. Preserve the
    # type and string conversion, allowing rounding in the sum itself.
    if expression == "str((M @ beta).sum())":
        assert type(value) is str and value == str(float(value))
        np.testing.assert_array_max_ulp(float(alone), float(value), maxulp=4)
    elif type(alone) is float:
        assert type(value) is float
        np.testing.assert_array_max_ulp(alone, value, maxulp=4)
    else:
        assert _same(alone, value)


def test_methods_that_change_an_array_are_refused(names):
    M, y = names["M"], names["y"]
    with XtX.design_fuse() as out:
        b = M.T @ y
        twice = b * 2
        # The product is computed at the first question. Its value must not change under the operations recorded before.
        for change in (lambda: b.sort(), lambda: b.fill(0), lambda: b.partition(1), lambda: b.put(0, 1)):
            with pytest.raises(TypeError, match="before mutating"):
                change()
        out.output(twice=twice)
    np.testing.assert_allclose(out["twice"], 2 * (M.T @ y))


def test_attributes_of_a_finished_block(names):
    with XtX.design_fuse() as out:
        b = names["M"].T @ names["y"]
        out.output(b=b)
    assert str(b) == repr(b) == "<finished design_fuse() operation>"
    with pytest.raises(RuntimeError, match="finished"):
        b.dtype
    with pytest.raises(AttributeError):
        b._private


def test_methods_of_a_remote_group_statistic():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 3 AS g, i AS x FROM range(30) t(i)")
        D = model_matrix("~x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g = XtX.design_groups(D, "g")
        with XtX.design_fuse() as out:
            means = XtX.design_statistic(D, "mean", by=g).values
            out.output(sum=means.sum(axis=0), largest=means.max())
    np.testing.assert_allclose(out["sum"], [3, 43.5])
    assert out["largest"] == 15.5


def test_copy_of_an_operation(names):
    M, y = names["M"], names["y"]
    expected = M.T @ y
    with XtX.design_fuse() as out:
        b = M.T @ y
        first, second = copy.copy(b), copy.deepcopy(b)
        first[0] = 0
        out.output(b=b, first=first, second=second)
    np.testing.assert_allclose(out["b"], expected)
    np.testing.assert_allclose(out["second"], expected)
    np.testing.assert_allclose(out["first"], np.r_[0, expected[1:]])


@pytest.mark.parametrize("compress", [False, True])
def test_results_do_not_share_an_array(names, compress):
    D = names["M"]
    if compress:
        duckdb = pytest.importorskip("duckdb")
        con = duckdb.connect()
        con.register("d", names["d"])
        D = model_matrix("~ f", con.table("d"), materializer=XtX.FormulaicMaterializer)
    with XtX.design_fuse(compress=compress) as out:
        a = D.T @ D
        out.output(twice=a * 2.0, again=a * 2.0, transpose=(a * 2.0).T, list=[a, a])
    results = [out["twice"], out["again"], out["transpose"], *out["list"]]
    for i, x in enumerate(results):
        assert not any(np.shares_memory(x, y) for y in results[:i])
    np.testing.assert_allclose(out["transpose"], out["twice"].T)
