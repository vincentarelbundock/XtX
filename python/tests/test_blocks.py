import numpy as np
import pytest
from _frames import design_matrix

import XtX


def test_shared_blocks():
    x = np.arange(5, dtype=float)
    x.flags.writeable = False
    codes = np.array([0, 1, 2, 1, 0], dtype=np.uint32)
    D = XtX.from_blocks([
        dict(names=["1"]), dict(names=["x"], values=[x]),
        dict(names=["b", "c"], codes=codes, positions=[1, 2]),
        dict(names=["xb", "xc"], codes=codes.view(), positions=[1, 2], values=[x.view()]),
    ], n=5)
    _, main, factor, interaction = D._structure.terms
    assert np.shares_memory(main.components[0].values, x)
    assert main.components[0] is interaction.components[0]
    assert factor.components[0] is interaction.components[1]
    b, c = codes == 1, codes == 2
    X = np.column_stack([np.ones(5), x, b, c, x*b, x*c])
    assert D.structured
    np.testing.assert_array_equal(np.asarray(D), X)
    np.testing.assert_array_equal(D.to_sparse().toarray(), X)
    np.testing.assert_array_equal(D.crossprod(), X.T @ X)
    np.testing.assert_array_equal(D @ np.arange(6), X @ np.arange(6))
    np.testing.assert_array_equal(D.T @ x, X.T @ x)
    np.testing.assert_array_equal(np.asarray(D[[2, 0]]), X[[2, 0]])


def test_partial_products_and_invalid_rows():
    block = dict(names=["a", "b", "c"], positions=[0, 2, 3], codes=[0, -1, 1, 2],
                 values=[[1, 2, 3, 4], [5, 6, 7, 8]])
    D = XtX.from_blocks([block], valid=[True, False, True, True])
    X = np.array([[1, 0, 0], [0, 3, 7], [0, 0, 0]])
    np.testing.assert_array_equal(D.index, [0, 2, 3])
    np.testing.assert_array_equal(np.asarray(D), X)
    np.testing.assert_array_equal(D.crossprod(), X.T @ X)


def test_sparse_level_ids():
    D = XtX.from_blocks([dict(names=["b"], codes=[3, 10**9, 1], positions=[10**9])], n=3)
    np.testing.assert_array_equal(np.asarray(D), [[0], [1], [0]])


@pytest.mark.parametrize("block", [
    dict(codes=[-1, 0]), dict(codes=[0., 1.]), dict(codes=[1]),
    dict(positions=[-1]), dict(positions=[1]), dict(positions=[]), dict(positions=[-1], codes=[0, 1]),
    dict(values=[[1, 2, 3]]), dict(values=[["a", "b"]]), dict(values=[[[1], [2]]]), dict(values=[1.0, 2.0]),
    dict(codes=[0, 1], names=["a", "b"], positions=[1, 0]), dict(names=["a", "b"], values=[[1, 2]]),
])
def test_invalid_block(block):
    entry = "codes" if "codes" in block and "positions" not in block else "positions" if "positions" in block else "values"
    with pytest.raises(ValueError, match=rf"`blocks\[1\]`: .*{entry}"):
        XtX.from_blocks([{"names": ["1"]}, {"names": ["a"], **block}], n=2)


def test_unknown_entries_of_a_block():
    # (`value=` was ignored, and gave a column of ones)
    with pytest.raises(TypeError, match=r"`blocks\[1\]` has an unknown entry, 'value'"):
        XtX.from_blocks([dict(names=["1"]), dict(names=["x"], value=[[2.0, 3.0]])], n=2)
    with pytest.raises(TypeError, match=r"`blocks\[0\]` has no `names`"):
        XtX.from_blocks([dict(values=[[2.0, 3.0]])], n=2)
    with pytest.raises(TypeError, match="`names` must be a list of strings, not 'x'"):
        XtX.from_blocks([dict(names="x")], n=2)
    with pytest.raises(ValueError, match=r"per row \(2\), not float64 values of shape \(3,\)"):
        XtX.from_blocks([dict(names=["x"], values=[np.ones(3)])], n=2)


@pytest.mark.parametrize("kwargs", [{}, dict(n=-1), dict(valid=[1, 0]), dict(n=2, valid=[True])])
def test_invalid_rows(kwargs):
    with pytest.raises(ValueError, match="`valid`"):
        XtX.from_blocks([], **kwargs)


def test_formulaic_and_blocks_share_component_behavior():
    import pandas as pd

    x = np.arange(6, dtype=float)
    g = np.array([0, 1, 2, 1, 0, 2])
    data = pd.DataFrame({"x": x, "g": pd.Categorical.from_codes(g, list("abc"))})
    formula = design_matrix("x*g", data)
    blocks = XtX.from_blocks([
        dict(names=["Intercept"]), dict(names=["x"], values=[x]),
        dict(names=formula.columns[2:4], codes=g, positions=[1, 2]),
        dict(names=formula.columns[4:], codes=g, positions=[1, 2], values=[x]),
    ], n=len(x))
    for design in (formula, blocks):
        intercept, numeric, factor, product = design._structure.terms
        assert [t.off for t in (intercept, numeric, factor, product)] == [0, 1, 2, 4]
        assert product.components[0] is numeric.components[0]
        assert product.components[1] is factor.components[0]
        assert design._structure.nvar == 2
    np.testing.assert_array_equal(np.asarray(blocks), np.asarray(formula))
    np.testing.assert_array_equal(blocks.crossprod(), formula.crossprod())
    np.testing.assert_array_equal(np.asarray(design_matrix(formula, data.head(2))), np.asarray(blocks[:2]))


def test_full_and_reduced_encodings_stay_distinct():
    import pandas as pd
    from formulaic import model_matrix

    data = pd.DataFrame({"g": list("abcabc"), "h": list("uvuvuv")})
    formula = "0 + g + h + g:h"
    design = design_matrix(formula, data)
    full, other, product = design._structure.terms
    assert full.components[0].var == product.components[0].var
    assert full.components[0] is not product.components[0]
    assert other.components[0] is product.components[1]
    np.testing.assert_array_equal(np.asarray(design), np.asarray(model_matrix(formula, data)))


def test_polars_blocks_with_mask_and_shared_inputs():
    pl = pytest.importorskip("polars")
    x = pl.Series("x", [1., 2., 3., 4.])
    g = pl.Series("g", [0, 1, 2, 1], dtype=pl.UInt32)
    D = XtX.from_blocks([
        dict(names=["a", "c"], codes=g, positions=[0, 2]),
        dict(names=["xa", "xc"], codes=g.clone(), values=[x], positions=[0, 2]),
    ], valid=pl.Series([True, False, True, True]))
    np.testing.assert_array_equal(D.index, [0, 2, 3])
    np.testing.assert_array_equal(np.asarray(D), [[1, 0, 1, 0], [0, 1, 0, 3], [0, 0, 0, 0]])
    main, interaction = D._structure.terms
    assert main.components[0] is interaction.components[1]


def test_numeric_block_selected_columns():
    D = XtX.from_blocks([dict(names=["a", "c"], values=[[1, 2], [3, 4], [5, 6]], positions=[0, 2])], n=2)
    np.testing.assert_array_equal(np.asarray(D), [[1, 5], [2, 6]])


@pytest.mark.parametrize("name", ["Int128", "UInt128"])
def test_polars_wide_integers(name):
    pl = pytest.importorskip("polars")
    if not hasattr(pl, name):
        pytest.skip(f"Polars does not have {name}")
    x = pl.Series([-2 if name == "Int128" else 2, None, 2**80], dtype=getattr(pl, name))
    D = XtX.from_blocks([dict(names=["x"], values=[x])], valid=x.is_not_null())
    X = x.drop_nulls().cast(pl.Float64).to_numpy()[:, None]
    np.testing.assert_array_equal(D.index, [0, 2])
    np.testing.assert_array_equal(np.asarray(D), X)
    np.testing.assert_allclose(D.crossprod(), X.T @ X)


@pytest.mark.parametrize("order", ["g1", "1g1", "xgs1", "x1gs", "1xgs"])
def test_intercept_in_any_column(order):
    """The fast product of an intercept and one factor reads the intercept in the first column."""
    x, g = np.array([1., 2., 4., 8., 16.]), np.array([0, 1, 1, 2, 0])
    block = {"1": dict(names=["1"]), "x": dict(names=["x"], values=[x]),
             "g": dict(names=["b", "c"], codes=g, positions=[1, 2]),
             "s": dict(names=["x:b", "x:c"], codes=g, positions=[1, 2], values=[x])}
    D = XtX.from_blocks([block[k] for k in order], n=5)
    X = np.asarray(D)
    b, y = np.arange(1., D.p + 1), np.array([3., 1., 4., 1., 5.])
    np.testing.assert_array_equal(D @ b, X @ b)
    np.testing.assert_array_equal(D.sum(axis=1), X.sum(axis=1))
    np.testing.assert_allclose(XtX.gram_operator(D).mult(b), X.T @ (X @ b))
    np.testing.assert_allclose(XtX.qr(D).fitted(y), X @ np.linalg.lstsq(X, y, rcond=None)[0])


@pytest.mark.parametrize("codes, positions", [
    ([2**60, 2**60 + 1, 2**60 + 1, 5], [2**60, 2**60 + 1]),  # the second level had zeros
    ([2**63, 2**63 + 1, 5], [5, 2**63]),  # the second row had the level of the first
    ([2**63, 2**63 + 1, 5], [5, 2**63 + 1]), ([2**64 - 1, 2**64 - 2], [0, 2**64 - 1])])
def test_codes_beyond_doubles(codes, positions):
    """Codes such as hashes are compared as integers."""
    D = XtX.from_blocks([dict(names=["a", "b"], codes=np.array(codes, dtype=np.uint64), positions=positions)],
                        n=len(codes))
    np.testing.assert_array_equal(np.asarray(D), [[float(c == p) for p in positions] for c in codes])


@pytest.fixture
def local_threads():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def test_borrowed_column_rechecks_both_verdicts(local_threads):
    x = np.arange(4.)
    view = x.view()
    view.flags.writeable = False
    D = XtX.from_blocks([dict(names=["x"], values=[view])], n=4)
    assert np.shares_memory(D._matrix_view(), x)
    assert XtX.design_finite(D) and D.structured
    x[1] = np.nan
    assert not XtX.design_finite(D) and not D.structured
    # Both inputs below decline the structured path, but only one is finite.
    x[1] = 2.**800
    assert XtX.design_finite(D) and not D.structured
    x[1] = np.inf
    assert not XtX.design_finite(D)
    x[1] = 1.
    assert XtX.design_finite(D) and D.structured


def _slopes(x):
    return XtX.from_blocks([dict(names=["1"]),
                            dict(names=["a", "b"], codes=[0, 1, 0, 1], values=[x])], n=4)


def test_borrowed_slopes_subsets_and_combinations(local_threads):
    x = np.arange(1., 5.)
    D = _slopes(x)
    J = D + _slopes(np.ones(4))
    cols, joint = D[:, [0]], J[:, [0]]
    b = np.array([1., 2., 3.])
    for value in (2., np.nan, np.inf, -np.inf, 8.):
        x[1] = value
        with np.errstate(invalid="ignore"):
            fresh = np.asarray(_slopes(x.copy()))
            assert XtX.design_finite(D) == np.isfinite(value)
            assert XtX.design_finite(J) == np.isfinite(value)
            np.testing.assert_array_equal(D @ b, fresh @ b)
            np.testing.assert_array_equal(D.T @ D, fresh.T @ fresh)
            np.testing.assert_array_equal(cols @ b[:1], np.ones(4))
            np.testing.assert_array_equal(joint @ b[:1], np.full(4, 2.))


def test_borrowed_slopes_snapshots(local_threads):
    x = np.arange(1., 5.)
    D = _slopes(x)
    rows = D[[1, 0]]
    filtered = XtX.from_blocks([dict(names=["x"], values=[x])], valid=[True, True, False, False])
    assert rows._owns_storage() and filtered._owns_storage()
    qr = XtX.qr(D)
    y = np.array([1., 4., 2., 3.])
    coef, fitted = qr.coef(y), qr.fitted(y)
    x[:] = np.nan
    assert XtX.design_finite(rows) and XtX.design_finite(filtered)
    np.testing.assert_array_equal(qr.coef(y), coef)
    np.testing.assert_array_equal(qr.fitted(y), fitted)
    assert not XtX.design_finite(D)


def test_unaligned_block_has_one_consistent_copy(local_threads):
    x = np.ndarray(4, dtype=np.float64, buffer=bytearray(33), offset=1)
    x[:] = np.arange(4.)
    D = XtX.from_blocks([dict(names=["x"], values=[x])], n=4)
    assert D.structured and D._owns_storage()
    x[:] = np.nan
    np.testing.assert_array_equal(np.asarray(D)[:, 0], np.arange(4.))
    np.testing.assert_array_equal(D.T @ np.ones(4), [6.])
