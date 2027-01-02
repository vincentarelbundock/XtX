"""Structural layout, row membership and lifetime are independent."""

import pickle

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX
from XtX import _formulaic
from XtX._storage import freeze_design


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def test_layout_rebind_and_gather():
    data = pd.DataFrame({"x": [2., 3., 5., 7.], "g": list("abca")})
    d = design_matrix("x*g", data)
    schema = d._structure.schema
    assert [(s.kind, s.width) for s in schema.slots] == [("n", 1), ("f", 3)]
    one, x, g, product = schema.blocks
    assert one.inputs == () and product.inputs == x.inputs + g.inputs
    with pytest.raises(AttributeError):
        product.off = 0
    assert type(g.inputs[0][1].data) is bytes

    other = pd.DataFrame({"x": [11., 13.], "g": list("ca")})
    pred = d.model_spec.get_model_matrix(other)
    assert pred._structure.schema is schema
    np.testing.assert_array_equal(np.asarray(pred), [[1., 11., 0., 1., 0., 11.], [1., 13., 0., 0., 0., 0.]])
    assert pred._row_origin is not d._row_origin
    gathered = d[[2, 0, 2]]
    assert gathered._structure.schema is schema
    assert gathered._row_origin is d._row_origin
    np.testing.assert_array_equal(gathered._row_selection, [2, 0, 2])
    gathered = pickle.loads(pickle.dumps(gathered))
    np.testing.assert_array_equal(np.asarray(gathered), np.asarray(d)[[2, 0, 2]])
    assert gathered.model_spec.get_model_matrix(other)._structure.schema is gathered._structure.schema


def test_partition_separate_from_encoding(monkeypatch):
    data = pd.DataFrame({"g": list("abcabc"), "h": list("uvuvuv")})
    d = design_matrix("0 + g + h + g:h", data)
    full, _, product = d._structure.terms
    assert full.components[0].codes is product.components[0].codes
    a, _, b = d._structure.schema.blocks
    assert a.inputs[0][0] is b.inputs[0][0]
    assert a.inputs[0][1] != b.inputs[0][1]
    monkeypatch.setattr(_formulaic, "IMPLICIT", False)
    dense_tables = d.model_spec.get_model_matrix(data)
    assert dense_tables._structure.schema is not d._structure.schema
    np.testing.assert_array_equal(np.asarray(dense_tables), np.asarray(d))


def test_mixed_lifetimes():
    x = np.arange(4.)
    z = np.frombuffer(np.arange(4.).tobytes())
    d = XtX.from_blocks([dict(names=["x"], values=[x]), dict(names=["z"], values=[z])], n=4)
    borrowed, owned = d._structure.buffers.values()
    assert borrowed.borrowed and not owned.borrowed
    assert owned.array.base is z.base
    assert d.structured
    handle = d._core_design()
    captured = freeze_design(d)
    assert captured._structure.schema is d._structure.schema
    assert captured._structure.buffers[1].array is owned.array
    x[0] = np.nan
    assert d._core_design() is handle and not d.structured
    assert captured.structured and captured._owns_storage()
    x[0] = 1.
    assert d.structured


def test_formula_numeric_owns_data_and_dense_gathers_keep_order():
    x = np.arange(4.)
    data = pd.DataFrame({"x": x}, index=list("abcd"), copy=False)
    d = design_matrix("0 + x", data)
    assert d._owns_storage()
    x[:] = np.nan
    np.testing.assert_array_equal(np.asarray(d)[:, 0], np.arange(4.))
    dense = XtX.from_array(data)
    sub = dense[[3, 2, 0]][[1, 0]]
    assert sub._row_origin is dense._row_origin and sub.index.tolist() == ["c", "d"]
    np.testing.assert_array_equal(sub._row_selection, [2, 3])
