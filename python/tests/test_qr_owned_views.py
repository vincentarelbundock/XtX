"""QR captures local rows once, including selected and combined designs."""

import numpy as np
import pytest

import XtX


@pytest.fixture(autouse=True)
def _threads():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def _no_expansion(self):
    pytest.fail("ordinary QR expanded a local view")


def test_selected_factor_with_empty_level_and_repeats(monkeypatch):
    i = np.arange(24)
    g, x = i % 3, i - 11.5
    D = XtX.from_blocks([
        dict(names=["1"]), dict(names=["x"], values=[x]),
        dict(names=["b", "c", "empty"], codes=g, positions=[1, 2, 3]),
    ], n=len(i))
    X = np.column_stack([np.ones(len(i)), g == 2, x])
    y = np.column_stack([i % 5, i % 7])
    monkeypatch.setattr(XtX.DesignColumns, "to_numpy", _no_expansion)
    q = XtX.qr(D[:, [0, 3, 1, 4, 1]])
    x[:] = np.nan
    assert q.rank == 3
    np.testing.assert_array_equal(q.pivot[:3], [0, 1, 2])
    np.testing.assert_allclose(q.fitted(y), X @ np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-12)
    np.testing.assert_allclose(q.Q() @ q.R()[:3, :3], X, atol=1e-12)


def test_combination_keeps_values_and_scales(monkeypatch):
    i = np.arange(16.)
    a = np.asfortranarray(np.column_stack([i, i % 3]))
    b = np.asfortranarray(np.column_stack([i % 2, i % 5]))
    s, t = 1 + i / 16, 2 - i / 32
    X = (s[:, None] * a - b) * t[:, None]
    monkeypatch.setattr(XtX.DesignCombination, "to_numpy", _no_expansion)
    q = XtX.qr((XtX.from_array(a) * s - XtX.from_array(b)) * t)
    a[:] = b[:] = s[:] = t[:] = 0.
    np.testing.assert_allclose(q.coef(i), np.linalg.lstsq(X, i, rcond=None)[0], atol=1e-12)


def test_borrowed_matrix_captures_only_selected_values(monkeypatch):
    i = np.arange(12.)
    a = np.full((len(i), 16), np.nan, order="F")
    a[:, 11], a[:, 2] = 1., i
    w = 1 + i / 16
    view = (XtX.from_array(a) * w)[:, [11, 2]]
    monkeypatch.setattr(XtX.DesignColumns, "to_numpy", _no_expansion)
    q = XtX.qr(view)
    a[:] = w[:] = 0.
    assert q.design._owns_storage() and q.design._matrix_view().shape == (len(i), 2)
    np.testing.assert_allclose(q.coef((1 + i / 16) * (i + 2)), [2., 1.], atol=1e-12)


def test_range_repair_uses_the_view_and_rejects_nonfinite_entries():
    X = np.array([[1., 0.], [0., 1.], [1., 1.], [-1., 1.]])
    D = XtX.from_array(np.column_stack([np.ldexp(X, [-600, 600]), np.full(len(X), np.nan)]))
    y = X @ [2., 3.]
    q = XtX.qr(D[:, [0, 1]])
    np.testing.assert_allclose(q.fitted(y), y, atol=1e-12)
    np.testing.assert_allclose(np.ldexp(q.coef(y), [-600, 600]), [2., 3.], atol=1e-12)
    with pytest.raises(ValueError, match="NA/NaN/Inf"):
        XtX.qr(D[:, [0, 2]])


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("cols", [[0, 1], [1, 0, 1]])
def test_qr_selected_snapshot_preserves_source_positions(order, cols):
    x = XtX.from_array(np.array(np.arange(24.).reshape(6, 4), order=order))
    selected = x[:, cols]
    captured = XtX.qr(selected).design
    np.testing.assert_array_equal(captured.crossprod(x), selected.crossprod(x))
    for a in selected, captured:
        with pytest.raises(ValueError, match="same order"):
            a.crossprod(x[::-1])
