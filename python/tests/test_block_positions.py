"""Only an explicit read of a full block index needs all n positions."""

import pickle

import numpy as np
import pytest

import XtX
from XtX._storage import freeze_design


@pytest.mark.parametrize("valid", [None, np.ones(4, dtype=bool)])
def test_identity_positions_are_lazy(valid):
    d = XtX.from_blocks([dict(names=["x"], values=[np.arange(4.)])], n=4, valid=valid)
    group = XtX.design_groups(d, [0, 1, 0, 1])
    indicators = XtX.from_blocks([dict(names=["a", "b"], codes=group)], n=4)
    views = [freeze_design(d), pickle.loads(pickle.dumps(d)), d[:, [0, 0]], d + d, indicators]
    np.testing.assert_array_equal(d[[-1, 0, -1]].index, [3, 0, 3])
    with pytest.raises(ValueError, match="same rows"):
        XtX.column_stack([indicators, d[::-1]])
    assert d._structure.index is None and d._row_selection is None
    assert all("index" not in vars(view) for view in [*views, d])
    for view in [*views, d]:
        index = view.index
        assert isinstance(index, np.ndarray) and index is view.index
        assert not index.flags.writeable
        np.testing.assert_array_equal(index, np.arange(4))
    restored = pickle.loads(pickle.dumps(d))
    np.testing.assert_array_equal(restored.index, np.arange(4))
    assert not restored.index.flags.writeable


def test_reading_positions_does_not_create_labels():
    pd = pytest.importorskip("pandas")
    d = XtX.from_blocks([dict(names=["x"], values=[np.arange(3.)])], n=3)
    labeled = pd.Series([1., 2., 3.], index=list("abc"))
    assert (d * labeled).index.equals(labeled.index)
    assert "index" not in vars(d)
    np.testing.assert_array_equal(d.index, np.arange(3))
    for x in (d, freeze_design(d), pickle.loads(pickle.dumps(d))):
        assert XtX.column_stack([x, labeled]).index.equals(labeled.index)
    d.index = np.arange(3)
    for x in (d, freeze_design(d), pickle.loads(pickle.dumps(d))):
        with pytest.raises(ValueError, match="row indexes"):
            XtX.column_stack([x, labeled])
