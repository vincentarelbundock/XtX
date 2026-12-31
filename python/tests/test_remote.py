"""Remote designs: the rows stay in DuckDB (XtX._remote)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix, duckdb

import XtX


GOLDEN = Path(__file__).resolve().parents[2] / "r" / "inst" / "remote-golden"
RTOL = 1e-12


def _frame(n=400, seed=1, na=False):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "y": rng.normal(size=n),
        "y2": rng.normal(size=n),
        "x": rng.normal(size=n),
        "z": rng.uniform(0.5, 2.0, size=n),
        "f": rng.choice(["a", "b", "c", "d"], size=n),
        "h": rng.choice(["u", "v", "w"], size=n),
        "lg": rng.random(n) < 0.4,
        "k": rng.integers(1, 5, size=n),
        "w": rng.uniform(0.5, 2.0, size=n),
        "g": rng.integers(0, 4, size=n),
    })
    if na:
        d.loc[rng.choice(n, 25, replace=False), "x"] = np.nan
        d.loc[rng.choice(n, 20, replace=False), "f"] = None
    return d


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def _load(con, d, name="d"):
    con.register("__tmp", d)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM __tmp")
    con.unregister("__tmp")
    # what the in-memory design sees: the table as DuckDB returns it
    return con.execute(f"SELECT * FROM {name}").df()


def _same(a, b, rtol=RTOL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    scale = max(np.nanmax(np.abs(b)), 1e-300)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.nanmax(np.abs(a - b)) <= rtol * scale


FORMULAS = [
    "y ~ x + z",
    "y ~ f + x",
    "y ~ f * x",
    "y ~ f * h",
    "y ~ f + h + x",
    "y ~ f:h + x",
    "y ~ 0 + f + x",
    "y ~ lg + x",
    "y ~ C(lg) + x",
    "y ~ C(k) + x",
    "y ~ np.log(z) + I(x ** 2) + np.sqrt(z) + abs(x) + I(np.exp(x) / 3)",
    "y ~ f * np.log(z)",
    "y ~ f:h:x",
]


@pytest.mark.parametrize("formula", FORMULAS)
def test_products_match_memory(con, formula):
    d = _frame()
    df = _load(con, d)
    D = design_matrix(formula, con, table="d")
    E = design_matrix(formula, df)
    assert D.columns == E.columns
    assert D.shape == E.shape
    _same(D.crossprod(), E.crossprod())
    _same(D.T @ "y", E.T @ df["y"].to_numpy())
    _same(D.T @ ["y", "y2"], E.T @ df[["y", "y2"]].to_numpy())
    _same(D.sum(), E.sum())
    _same(D.mean(), E.mean())
    # a SQL expression of the table as the response
    _same(D.T @ "y * 2 + x", E.T @ (df["y"] * 2 + df["x"]).to_numpy())


@pytest.mark.parametrize("formula", ["y ~ f * x", "y ~ f + h + x", "y ~ lg + x"])
def test_weights(con, formula):
    df = _load(con, _frame())
    D = design_matrix(formula, con, table="d")
    E = design_matrix(formula, df)
    w = df["w"].to_numpy()
    _same(D.T @ (D.column("w")[:, None] * D), E.T @ (w[:, None] * E))
    _same(D.sum(weights="w"), E.sum(weights=w))
    _same(D.mean(weights="w"), E.mean(weights=w))
    _same(D.T @ (D.column("w * 2")[:, None] * D), E.T @ ((w * 2)[:, None] * E))


@pytest.mark.parametrize("by", ["g", "f", "k"])
@pytest.mark.parametrize("formula", ["y ~ f * x", "y ~ h + x + z"])
def test_grouped_sums(con, formula, by):
    df = _load(con, _frame())
    D = design_matrix(formula, con, table="d")
    E = design_matrix(formula, df)
    for stat in ("sum", "mean"):
        a = XtX.design_statistic(D, stat, by=by)
        b = XtX.design_statistic(E, stat, by=df[by])
        assert list(a.columns) == list(b.columns)
        assert list(a.index) == list(b.index)
        _same(a.to_numpy(), b.to_numpy())
        a = XtX.design_statistic(D, stat, by=by, weights="w")
        b = XtX.design_statistic(E, stat, by=df[by], weights=df["w"].to_numpy())
        _same(a.to_numpy(), b.to_numpy())
    _same(XtX.design_statistic(D, "mean"), XtX.design_statistic(E, "mean"))
    _same(XtX.design_statistic(D, "sum", weights="w"), XtX.design_statistic(E, "sum", weights=df["w"].to_numpy()))


def test_missing_values(con):
    d = _frame(na=True)
    df = _load(con, d)
    formula = "y ~ f * x + h"
    D = design_matrix(formula, con, table="d")
    E = design_matrix(formula, df)
    assert D.n == E.n < len(df)
    keep = E.index
    assert D.columns == E.columns
    _same(D.crossprod(), E.crossprod())
    # the rows of the design are those with every variable present
    _same(D.T @ "y", E.T @ df.loc[keep, "y"].to_numpy())
    _same(D.T @ (D.column("w")[:, None] * D), E.T @ (df.loc[keep, "w"].to_numpy()[:, None] * E))
    _same(XtX.design_statistic(D, "sum", by="g").to_numpy(),
          XtX.design_statistic(E, "sum", by=df.loc[keep, "g"]).to_numpy())


def test_missing_response_and_weight(con):
    d = _frame()
    d.loc[3, "y"] = np.nan
    d.loc[5, "w"] = np.nan
    _load(con, d)
    D = design_matrix("y ~ f + x", con, table="d")
    # a missing response: its column of X'y is missing, as in R; a missing weight: everything is
    out = D.T @ ["y", "y2"]
    assert np.isnan(out[:, 0]).all() and np.isfinite(out[:, 1]).all()
    assert np.isnan(D.T @ (D.column("w")[:, None] * D)).all()
    assert np.isnan(D.sum(weights="w")).all()
    assert np.isfinite(D.crossprod()).all()


def test_view_source(con):
    # the rows of a query: a view, or a temporary view, as `table`
    df = _load(con, _frame())
    con.execute("CREATE VIEW dv AS SELECT * FROM d WHERE g < 2")
    con.execute("CREATE TEMP VIEW dtv AS SELECT * FROM d WHERE g < 2")
    E = design_matrix("y ~ f + x", df[df["g"] < 2])
    for view in ("dv", "dtv"):
        D = design_matrix("y ~ f + x", con, table=view)
        _same(D.crossprod(), E.crossprod())
        _same(D.T @ "y", E.T @ df.loc[df["g"] < 2, "y"].to_numpy())
        assert D.n == E.n


def test_temporary_view_on_a_read_only_database(tmp_path):
    # a database opened read-only takes a temporary view (not a view, nor a table): the rows of a query there too
    path = str(tmp_path / "d.duckdb")
    rw = duckdb.connect(path)
    df = _load(rw, _frame())
    rw.execute("CREATE VIEW dv AS SELECT * FROM d WHERE g < 2")
    rw.close()
    ro = duckdb.connect(path, read_only=True)
    try:
        with pytest.raises(duckdb.Error, match="read-only"):
            ro.execute("CREATE VIEW nope AS SELECT * FROM d")
        ro.execute("CREATE TEMP VIEW dtv AS SELECT * FROM d WHERE g < 2")
        E = design_matrix("y ~ f + x", df[df["g"] < 2])
        b = np.arange(1.0, E.shape[1] + 1)
        for view in ("dv", "dtv"):
            D = design_matrix("y ~ f + x", ro, table=view)
            _same(D.crossprod(), E.crossprod())
            _same(np.sort(np.asarray(D @ b)), np.sort(E @ b))
            assert D.n == E.n
    finally:
        ro.close()


def test_enum_levels_follow_the_type(con):
    d = _frame()
    con.execute("CREATE TYPE lv AS ENUM ('d', 'c', 'b', 'a')")
    _load(con, d)
    con.execute("CREATE TABLE e AS SELECT * REPLACE (CAST(f AS lv) AS f) FROM d")
    df = con.execute("SELECT * FROM e").df()
    D = design_matrix("y ~ f + x", con, table="e")
    E = design_matrix("y ~ f + x", df)
    assert D.columns == E.columns
    _same(D.crossprod(), E.crossprod())


def test_levels_ordered_as_formulaic(con):
    # text sorts as strings; a boolean has False before True; integers sort as numbers
    df = _load(con, _frame().assign(f=lambda t: t["f"].map({"a": "10", "b": "9", "c": "Z", "d": "a"})))
    for formula in ["y ~ f + lg + C(k)", "y ~ C(k):f"]:
        D = design_matrix(formula, con, table="d")
        E = design_matrix(formula, df)
        assert D.columns == E.columns
        _same(D.crossprod(), E.crossprod())


def _spy_on_paths(monkeypatch):
    """(tables built, pairs added cell by cell) of each Gram matrix that the core assembles."""
    from XtX import _core

    paths, run = [], _core.remote_gram

    def spy(*args):
        out = run(*args)
        paths.append(out[1:])
        return out

    monkeypatch.setattr(_core, "remote_gram", spy)
    return paths


def test_high_cardinality_pair_takes_the_direct_path(con, monkeypatch):
    # the table of cells of the pair (a, b) has about 60 x 60 entries: more than a cap of 1000 cells
    # (the core's own, 2^23 cells, takes some 3000 levels each and 12000 rows)
    from XtX import _remote

    monkeypatch.setattr(_remote, "_CELL_CAP", 1000.0)
    rng = np.random.default_rng(3)
    n = 400
    d = pd.DataFrame({"y": rng.normal(size=n), "a": rng.integers(0, 60, n).astype(str),
                      "b": rng.integers(0, 60, n).astype(str)})
    df = _load(con, d)
    D = design_matrix("y ~ a + b", con, table="d")
    E = design_matrix("y ~ a + b", df)
    paths = _spy_on_paths(monkeypatch)
    _same(D.crossprod(), E.crossprod())
    assert paths[0][1] > 0


def test_low_cardinality_pair_takes_the_dense_path(con, monkeypatch):
    df = _load(con, _frame())
    D = design_matrix("y ~ f + h", con, table="d")
    paths = _spy_on_paths(monkeypatch)
    D.crossprod()
    assert paths[0][0] > 0 and paths[0][1] == 0


def test_errors(con):
    _load(con, _frame())
    D = lambda f, **k: design_matrix(f, con, **({"table": "d"} | k))
    with pytest.raises(NotImplementedError, match="no SQL translation"):
        D("y ~ np.sin(x)")
    with pytest.raises(NotImplementedError, match="no SQL translation"):
        D("y ~ x.clip(0, 1)")
    for f in ("y ~ nope", "y ~ C(nope)", "y ~ x + np.log(nope)"):  # (only what is wrong)
        with pytest.raises(ValueError, match=r"^The remote data has no column `nope`\.$"):
            D(f)
    with pytest.raises(NotImplementedError):
        D("y ~ poly(x, 2)")
    with pytest.raises(ValueError, match="A connection needs the name of a table"):
        design_matrix("y ~ x", con)
    with pytest.raises(ValueError, match="`materializer_params` are for lazy frames"):
        design_matrix("y ~ x", _frame(), table="d")
    with pytest.raises(TypeError, match="sql"):  # (a query is given as a view)
        design_matrix("y ~ x", con, sql="SELECT * FROM d")
    with pytest.raises(NotImplementedError):
        D("y ~ x", na_action="ignore")
    X = D("y ~ f + x")
    with pytest.raises(TypeError):
        X.T @ 3
    # (a bare name given for a column is a column too, never SQL text)
    for call in (lambda: X.T @ "nope", lambda: X.T @ ["y", "nope"], lambda: X.T @ (X.column("nope")[:, None] * X),
                 lambda: XtX.design_statistic(X, "sum", by="nope"), lambda: X.column("nope"), lambda: XtX.qr(X, y="nope")):
        with pytest.raises(ValueError, match=r"^The remote data has no column `nope`\.$"):
            call()
    np.testing.assert_allclose(X.T @ "y * 2", 2 * (X.T @ "y"))
    with pytest.raises(duckdb.Error):  # (SQL text is the database's to check)
        X.T @ "nope + 1"
    with pytest.raises(ValueError):
        X.sum(axis=2)
    con.execute("CREATE TEMP VIEW none AS SELECT * FROM d WHERE g < 0")
    empty = design_matrix("y ~ x", con, table="none")
    np.testing.assert_array_equal(empty.crossprod(), np.zeros((2, 2)))
    assert empty.n == 0
    with pytest.raises(TypeError):
        XtX.design_statistic(X, "sum", by=np.arange(3))


def test_null_group_values_raise(con):
    d = _frame()
    d["gg"] = d["g"].astype("Int64")
    d.loc[2, "gg"] = pd.NA
    _load(con, d)
    X = design_matrix("y ~ f + x", con, table="d")
    with pytest.raises(ValueError, match="missing"):
        XtX.design_statistic(X, "sum", by="gg")


def test_python_exception_frees(con):
    # a failing statement (after the plan was made) leaves nothing behind: run many times
    _load(con, _frame())
    X = design_matrix("y ~ f * h + x", con, table="d")
    for _ in range(200):
        with pytest.raises(duckdb.Error):
            X.T @ "nope + 1"
    _same(X.crossprod(), X.crossprod())


def _domain_frame(n=300, seed=7):
    # v - 2 is positive except on rows where v is missing or below 2, whose only level of f is "e"; numeric
    # transforms of v are undefined at 1
    d = _frame(n, seed)
    rng = np.random.default_rng(seed)
    d["v"] = rng.uniform(2.5, 5.0, size=n)
    d.loc[:9, "v"] = 1.0
    d.loc[:9, "f"] = "e"
    d.loc[10:19, "v"] = np.nan
    d.loc[20:29, "h"] = None
    return d


DOMAIN_FORMULAS = [
    "y ~ np.log(v - 2) + f",
    "y ~ np.sqrt(v - 2) * f + h",
    "y ~ 0 + f:h + np.log(v - 2)",
    "y ~ f:np.sqrt(v - 2) + C(k) + lg",
    "y ~ np.log(v - 2):f:h + x",
]


@pytest.mark.parametrize("source", ["table", "view", "parquet"])
@pytest.mark.parametrize("formula", DOMAIN_FORMULAS)
def test_transforms_undefined_at_one_keep_levels(con, tmp_path, formula, source):
    # the structure of a remote design does not evaluate numeric expressions (at a stand-in value where
    # they may be undefined, losing the levels of the factors): its columns, rows and products are those
    # of the design of the table in memory
    df = _load(con, _domain_frame())
    if source == "table":
        D = design_matrix(formula, con, table="d")
    elif source == "view":
        con.execute("CREATE TEMP VIEW dv AS SELECT * FROM d WHERE TRUE")
        D = design_matrix(formula, con, table="dv")
    else:
        path = tmp_path / "d.parquet"
        con.execute(f"COPY d TO '{path}' (FORMAT PARQUET)")
        D = design_matrix(formula, str(path))
    with np.errstate(invalid="ignore"):
        E = design_matrix(formula, df)
    assert D.columns == E.columns
    assert D.shape == E.shape and D.n == E.n <= len(df) - 20
    keep = E.index
    w = df.loc[keep, "w"].to_numpy()
    _same(D.crossprod(), E.crossprod())
    _same(D.T @ (D.column("w")[:, None] * D), E.T @ (w[:, None] * E))
    _same(D.T @ "y", E.T @ df.loc[keep, "y"].to_numpy())
    _same(D.sum(weights="w"), E.sum(weights=w))


def test_bare_function_spellings(con):
    # sqrt(), abs(), log(), exp() as the translator reads them, without numpy's prefix: the SQL computes
    # them, the prototype never evaluates them (formulaic in memory knows no sqrt)
    df = _load(con, _domain_frame())
    D = design_matrix("y ~ sqrt(v - 2) + abs(x) + log(z) + exp(x) + f", con, table="d")
    with np.errstate(invalid="ignore"):
        E = design_matrix("y ~ np.sqrt(v - 2) + np.abs(x) + np.log(z) + np.exp(x) + f", df)
    assert D.columns == ["Intercept", "sqrt(v - 2)", "abs(x)", "log(z)", "exp(x)"] + E.columns[5:]
    _same(D.crossprod(), E.crossprod())


def test_prototype_reads_only_the_formula_columns(con, monkeypatch):
    # the structure is built from the levels of the categorical variables alone, not from a column of
    # every variable of a (wide) table
    d = _frame(50)
    d = pd.concat([d, pd.DataFrame(1.0, index=d.index, columns=[f"extra{j}" for j in range(200)])], axis=1)
    _load(con, d)
    seen = []
    from XtX import _formulaic  # (loaded on first use)

    design = _formulaic.design
    monkeypatch.setattr(_formulaic, "design", lambda f, data, *a, **k: seen.append(list(data.columns))
                        or design(f, data, *a, **k))
    D = design_matrix("y ~ f * x + np.log(z)", con, table="d")
    assert seen == []
    assert D.p == 9 and seen == [["f"]]


# ---- the golden corpus of the R package ------------------------------------

def _statements():
    lines, out, i = (GOLDEN / "statements.txt").read_text().split("\n"), {}, 0
    while i < len(lines) and lines[i]:
        _, case, kind, k = lines[i].split(" ")
        out.setdefault(case, {})[kind] = lines[i + 1:i + 1 + int(k)]
        i += int(k) + 1
    return out


def _products():
    lines, out = (GOLDEN / "products.txt").read_text().split("\n"), {}
    for i in range(0, len(lines) - 1, 2):
        _, case, key, nr, nc = lines[i].split(" ")
        v = [float.fromhex(x) for x in lines[i + 1].split()]
        out.setdefault(case, {})[key] = np.array(v).reshape(int(nc), int(nr)).T
    return out


# case: (formula, operation, response/group, weights, mean).  Cases Python cannot express: `logical`
# (R reads a logical column as a factor with the levels FALSE and TRUE; formulaic reads it as 0/1, or
# as a factor of the levels present with C()), `wy` (response weights).
CORPUS = {
    "numeric": ("y ~ x1 + x2", "moments", ["y"], None),
    "one_factor": ("y ~ f1 + x1", "moments", ["y"], None),
    "interaction": ("y ~ f1 * f2", "moments", ["y"], None),
    "three_factors": ("y ~ f1 + f2 + f3 + x1", "moments", ["y"], None),
    "grouping_sets": ("y ~ f1 + f2 + f3 + f4", "moments", ["y"], None),
    "factor_x_num": ("y ~ f1 * x1", "moments", ["y"], None),
    "expressions": ("y ~ np.log(x2) + I(x1 ** 2) + np.sqrt(x2)", "moments", ["y"], None),
    "weights": ("y ~ f1 + x1", "moments", ["y"], "w"),
    "two_responses": ("y ~ f1 + x1", "moments", ["y", "y2"], None),
    "colsums_group": ("y ~ f1 + x1", "colsums", "g", None),
    "colsums_mean_w": ("y ~ f1 * x1", "colsums", None, "w"),
}


@pytest.fixture(scope="module")
def golden():
    c = duckdb.connect()
    c.execute(f"""CREATE TABLE d AS SELECT * FROM read_csv('{GOLDEN / "data.csv"}', header = true,
        columns = {{'y': 'DOUBLE', 'y2': 'DOUBLE', 'x1': 'DOUBLE', 'x2': 'DOUBLE', 'f1': 'VARCHAR', 'f2': 'VARCHAR',
        'f3': 'VARCHAR', 'f4': 'VARCHAR', 'lg': 'BOOLEAN', 'w': 'DOUBLE', 'g': 'INTEGER'}})""")
    yield c
    c.close()


@pytest.mark.skipif(not GOLDEN.exists(), reason="the R corpus is not in this tree")
@pytest.mark.parametrize("case", list(CORPUS))
def test_statements_equal_r(golden, case):
    formula, op, arg, w = CORPUS[case]
    from formulaic import Formula, ModelSpec

    from XtX._remote import remote_design

    # (the response is a variable of R's description: the base statement reads it, and the filter drops its NULLs)
    f = Formula(formula)
    D, _ = remote_design(ModelSpec(f.rhs), golden, table="d", response=getattr(f, "lhs", None), _lhs=True)
    D._log.clear()
    if op == "moments":
        out = D._moments(arg, w, True)
    else:
        out = D._colsums(arg, w, case.startswith("colsums_mean"))
    want_sql = _statements()[case]["scan"]
    # (the statements name the table with its database and schema, and the golden ones do not)
    scans = [q.replace('"memory"."main".', "") for q in D._log if q.startswith("WITH b AS")]
    assert scans == want_sql
    want = _products()[case]
    if op == "moments":
        for key in ("xtx", "xty", "yty"):
            _same(out[key], want[key], 1e-10)
        assert D.n == want["n"][0, 0]
    elif isinstance(out, tuple):
        _same(out[1], want["sums"], 1e-10)
