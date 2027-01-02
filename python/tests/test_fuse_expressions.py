"""NumPy, SciPy and pandas consumers of prepared products and ordinary arrays."""

import copy
import warnings

import numpy as np
import pytest

import XtX

pd = pytest.importorskip("pandas")
scipy = pytest.importorskip("scipy")
import scipy.linalg  # noqa: E402
import scipy.stats  # noqa: E402

model_matrix = pytest.importorskip("formulaic").model_matrix

REPLACEMENTS = {"M.T @ M": "G", "M.T @ y": "r", "M.crossprod(weights=w)": "W"}
EXPRESSIONS = [
    'M.T @ M',
    'M.T @ y',
    'M.crossprod(weights=w)',
    'np.linalg.inv(M.T @ M)',
    'np.linalg.cholesky(M.T @ M)',
    'np.diag(M.T @ M)',
    'np.round(M.T @ M, 2)',
    '(M.T @ M)[1, 1]',
    '(M.T @ M) @ beta',
    'np.linalg.eigvalsh(M.T @ M)',
    'np.linalg.det(M.T @ M)',
    '(M.T @ M).shape',
    '(M.T @ M).shape[0]',
    'np.apply_along_axis(np.sum, 1, M.T @ M)',
    'np.allclose(M.T @ M, M.T @ M)',
    'np.array_equal(M.T @ M, M.T @ M)',
    '(M.T @ M).astype(float)',
    'np.abs(M.T @ M).max()',
    '(M.T @ M) == (M.T @ M).T',
    'np.linalg.cond(M.T @ M)',
    'np.squeeze((M.T @ y)[:, None])',
    'list(range((M.T @ M).shape[0]))',
    '(M.T @ M).copy()',
    '(M.T @ M).dtype',
    '(M.T @ M).size',
    '(M.T @ y).tolist()',
    '(M.T @ M).trace()',
    '(M.T @ M).diagonal()',
    '(M.T @ y).reshape(-1, 1)',
    '(M.T @ M).dot(beta)',
    '(M.T @ M).ravel()',
    '(M.T @ y).max()',
    '(M.T @ y).min()',
    '(M.T @ M).all()',
    '(M.T @ y).cumsum()',
    '(M.T @ y).clip(0)',
    '(M.T @ M).flat[0]',
    '(M.T @ M).flags.writeable',
    'max(M.T @ y)',
    'min(M.T @ y)',
    'sum(M.T @ y)',
    'sorted(M.T @ y)',
    'list(M.T @ y)',
    '[float(v) for v in M.T @ y]',
    'any(v > 0 for v in M.T @ y)',
    'tuple((M.T @ M)[0])',
    '-(M.T @ y)',
    '+(M.T @ y)',
    '(M.T @ y) // 1',
    '(M.T @ y) % 2',
    'divmod(M.T @ y, 2)[0]',
    '1 / (M.T @ y)',
    '2 ** (M.T @ y / 100)',
    '(M.T @ y > 0) & (M.T @ y < 5)',
    '~(M.T @ y > 0)',
    '(M.T @ y)[(M.T @ y) > 0]',
    '(M.T @ y)[1:3]',
    '(M.T @ M)[np.ix_([0, 1], [0, 1])]',
    '(M.T @ M)[..., None].shape',
    '(M.T @ M).T.shape',
    'scipy.linalg.solve(M.T @ M, M.T @ y)',
    'scipy.linalg.cho_solve(scipy.linalg.cho_factor(M.T @ M), M.T @ y)',
    'np.linalg.lstsq(M.T @ M, M.T @ y, rcond=None)[0]',
    'np.linalg.slogdet(M.T @ M)[1]',
    'np.linalg.solve(M.T @ M, M.T @ y)',
    'scipy.stats.norm.cdf(M.T @ y)',
    'pd.Series(M.T @ y)',
    'pd.DataFrame(M.T @ M)',
    'pd.Series(M.T @ y, index=list("abcdef"))',
    'np.einsum("ij,jk->ik", M.T @ M, V)',
    'np.dot(M.T @ M, beta)',
    'np.trace(M.T @ M)',
    'np.concatenate([M.T @ y, M.T @ y])',
    'np.isnan(M.T @ y).any()',
    'np.isfinite(M.T @ M).all()',
    'np.sqrt(np.diag(np.linalg.inv(M.T @ M)))',
    'np.sqrt(np.diagonal(np.linalg.inv(M.T @ M)))',
    'np.testing.assert_allclose(M.T @ M, M.T @ M)',
    'np.shape(M.T @ M)',
    'np.ndim(M.T @ M)',
    'np.size(M.T @ M)',
    'np.asarray(M.T @ M).sum()',
    'np.iscomplexobj(M.T @ M)',
    'np.zeros_like(M.T @ M)',
    'np.linalg.norm(M.T @ y)',
    'np.linalg.matrix_rank(M.T @ M)',
    'np.linalg.eigh(M.T @ M)[0]',
    'np.linalg.eigh(M.T @ M).eigenvalues',
    'np.linalg.qr(M.T @ M)[1]',
    'hasattr(M.T @ M, "shape")',
    'np.block([[M.T @ M, (M.T @ y)[:, None]], [(M.T @ y)[None, :], np.eye(1)]])',
    'np.append(M.T @ y, 1)',
    'np.r_[M.T @ y, 1]',
    'np.tril(M.T @ M)',
    'np.isclose(M.T @ y, 0)',
    'np.multiply.outer(M.T @ y, M.T @ y)',
    '(M.T @ y) @ (M.T @ y)',
    'beta @ (M.T @ M) @ beta',
]


@pytest.fixture(scope="module")
def names():
    rng = np.random.default_rng(1)
    n = 500
    x, y, z = rng.normal(size=(3, n))
    d = pd.DataFrame(dict(y=y, x=x, z=z, f=rng.choice(list("abcd"), n), w=rng.uniform(size=n)))
    M = model_matrix("~ x + z + f", d, materializer=XtX.FormulaicMaterializer).__wrapped__
    p = M.shape[1]

    def products(X, w, y):
        return dict(G=X.T @ X, r=X.T @ y, W=X.T @ (w[:, None] * X))

    step = XtX.design_prepare(products, M, coefficients=None, rows=("w", "y"))
    return {**vars(XtX), "step": step, "np": np, "pd": pd, "scipy": scipy, "d": d, "M": M, "y": d.y.to_numpy(),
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
def test_consumers_of_prepared_results(names, expression):
    step = names["step"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = eval(expression, names)
        for original, key in REPLACEMENTS.items():
            expression = expression.replace(original, key)
        assert "M" not in expression
        got = eval(expression, names | step(y=names["y"], w=names["w"]))
    if type(reference) is float:
        assert type(got) is float
        np.testing.assert_array_max_ulp(reference, got, maxulp=4)
    else:
        assert _same(reference, got)


def test_methods_of_a_remote_group_statistic():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 3 AS g, i AS x FROM range(30) t(i)")
        D = model_matrix("~x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g = XtX.design_groups(D, "g", lazy=True)
        means = XtX.design_statistic(D, "mean", by=g).values
        out = dict(sum=means.sum(axis=0), largest=means.max())
    np.testing.assert_allclose(out["sum"], [3, 43.5])
    assert out["largest"] == 15.5


def test_copy_of_an_operation(names):
    M, y = names["M"], names["y"]
    expected = M.T @ y
    b = M.T @ y
    first, second = copy.copy(b), copy.deepcopy(b)
    first[0] = 0
    np.testing.assert_allclose(b, expected)
    np.testing.assert_allclose(second, expected)
    np.testing.assert_allclose(first, np.r_[0, expected[1:]])


@pytest.mark.parametrize("remote", [False, True])
def test_results_do_not_share_an_array(names, remote):
    def products(X):
        a = X.T @ X
        return dict(first=a, second=a, again=X.T @ X)

    D = names["M"]
    if remote:
        con = pytest.importorskip("duckdb").connect()
        con.register("d", names["d"])
        D = model_matrix("~ f", con.table("d"), materializer=XtX.FormulaicMaterializer)
    try:
        step = XtX.design_prepare(products, D, coefficients=None)
        results = [*step().values(), *step().values()]
        for i, x in enumerate(results):
            np.testing.assert_array_equal(x, results[0])
            assert not any(np.shares_memory(x, y) for y in results[:i])
    finally:
        if remote:
            con.close()
