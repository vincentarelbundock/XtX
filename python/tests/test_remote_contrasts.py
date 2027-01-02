"""Remote contrasts use Formulaic's level order and coding on retained rows."""

import numpy as np
import pytest
from formulaic.errors import FactorEncodingError
from numpy.testing import assert_allclose

import XtX
from _frames import design_matrix, duckdb


@pytest.fixture
def con():
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("CREATE TYPE labels AS ENUM ('C', 'B', 'A', 'unused')")
        db.execute("""CREATE TABLE d AS SELECT i id, i-3 AS x,
                      ['A','B','C'][i%3+1]::labels AS f, ['a','b'][i%2+1] AS g FROM range(6) t(i)""")
        yield db


@pytest.mark.parametrize("formula", [
    "~ x * C(f, contr.sum) * g",
    "~ x * C(f, contrasts=contr.helmert) * C(g, contr.diff)",
    "~ f + C(f, contr.treatment('B')) + C(f, contr.poly):x",
    "~ C(f, contr.custom([[0, 2], [0.5, 0], [0, 0], [1, -1]])) * g",
    "~ C(f, contr.sum, levels=['A','B','C','extra']) * x",
])
def test_contrasts(con, formula, monkeypatch):
    data = con.execute("SELECT * FROM d ORDER BY id").df()
    local = design_matrix(formula, data)
    X = np.asarray(local)
    D = design_matrix(formula, con, table="d")
    assert D.columns == local.columns
    monkeypatch.setattr(np, "kron", lambda *args: pytest.fail("expanded a joint contrast table"))
    assert_allclose(D.T @ D, X.T @ X, atol=1e-12)
    cells = XtX.design_cells(D, by="id")
    assert_allclose(cells["X"][cells["by"].argsort()], X, atol=1e-12)
    B = np.arange(2*D.p).reshape(D.p, 2)
    for result, expected in [(XtX.column_stack([D]), X), (D @ B, X @ B)]:
        out = result.to_frame(keep="id", nm=[f"v{k}" for k in range(result.k)])
        assert_allclose(out.set_index("id").sort_index().to_numpy(), expected, atol=1e-12)


def test_only_observed_keys_must_belong_to_declared_levels(con):
    formula = "~ C(f, contr.sum, levels=['A','B']) + x"
    with pytest.raises(FactorEncodingError, match="new level"):
        design_matrix(formula, con, table="d").columns
    con.execute("UPDATE d SET x=NULL WHERE f='C'")
    D = design_matrix(formula, con, table="d")
    assert D.p == 3
    assert D.n == 4


def test_dynamic_contrast_arguments_are_not_evaluated(con):
    with pytest.raises(NotImplementedError, match="SQL translation"):
        design_matrix("~ C(f, contr.treatment(g.upper()))", con, table="d").columns


def test_prepared_and_quadratic_contrasts(con):
    def moments(X, w):
        return dict(gram=X.T @ (w[:, None] * X))

    formula = "~ x * C(f, contr.sum) * g"
    D = design_matrix(formula, con, table="d")
    frame = con.execute("SELECT * FROM d ORDER BY id").df()
    X = np.asarray(design_matrix(formula, frame))
    plan = XtX.design_compile(moments, designs=("X",), coefficients=None, rows="w")
    got = plan.bind(dict(X=D))(w="x")
    assert_allclose(got["gram"], X.T @ (frame.x.to_numpy()[:, None] * X))
    q = XtX.quadratic_diagonal(D, np.eye(D.p)).to_frame(keep="id")
    assert_allclose(q.sort_values("id").iloc[:, 1], (X * X).sum(axis=1))


@pytest.mark.parametrize("extra", ["'1'", "'01'", "'1.0'", "'foo'", "2.5"])
def test_ambiguous_key_rejected_before_sql_projection(con, extra):
    with pytest.raises(ValueError, match="whole-number levels"):
        design_matrix(f"~ C(id, contr.sum, levels=[0,1,2,3,4,5,{extra}])", con, table="d").columns


def test_projection_keys_match_source_types():
    from XtX._remote import _level_keys

    assert _level_keys("n", [1, 2, 3.0], {1: "1", 2: "2"}, "BIGINT") == ["1", "2", "3"]
    assert _level_keys("b", [True, False], {True: "true"}, "BOOLEAN") == ["true", "false"]
    assert _level_keys("f", ["01", "1"], {}, "VARCHAR") == ["01", "1"]
    for x in ["01", "1.0", "foo", 2.5]:
        with pytest.raises(ValueError, match="whole-number"):
            _level_keys("n", [1, 2, x], {1: "1", 2: "2"}, "BIGINT")
    with pytest.raises(ValueError, match="same database key"):
        _level_keys("n", [1, 2], {1: "1", 2: "1"}, "BIGINT")
    with pytest.raises(ValueError, match="Boolean levels"):
        _level_keys("b", ["true", False], {}, "BOOLEAN")
    with pytest.raises(ValueError, match="string levels"):
        _level_keys("s", [1, "2"], {}, "VARCHAR")
