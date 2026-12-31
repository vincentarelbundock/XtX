"""Bounds and arithmetic invariants of the shared SQL generator."""

from contextlib import closing
from itertools import permutations
import sqlite3

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import _core
from _frames import design_matrix


def test_generated_scans_check_the_base_for_volatility():
    base = "SELECT %s AS x FROM (SELECT * FROM d) AS s WHERE TRUE"
    assert _core.sql_fusible(base % "s.x", True)
    assert not _core.sql_fusible(base % "random()", True)
    # Unknown aggregate shapes still run unchanged, even with an ordinary base.
    q = f"WITH b AS ({base % 's.x'}) SELECT x FROM b"
    assert _core.sql_fuse([q, q], [[], []])[1] == [None, None]


def test_fusion_counts_every_key_in_both_groups():
    def sql(keys):
        fields = ", ".join(f"s.x{i} AS __xtx_c{i}" for i in keys)
        return f"SELECT {fields}, MIN(CAST(s.y AS DOUBLE)) AS lo FROM (SELECT * FROM t) AS s WHERE TRUE GROUP BY ALL"

    def grouped(keys, levels):
        _, parts = _core.sql_fuse([sql(key) for key in keys], [levels] * len(keys))
        return sum(p is not None for p in parts)

    for keys in permutations([(1,), (2,), (3,)]):
        # Each pair fits comfortably, but the full cartesian product exceeds 10,000.
        assert grouped(keys, [49, 49, 49]) == 2
        assert grouped(keys, [9, 9, 99]) == 3
        assert grouped(keys, [9, 9, 100]) == 2
        assert grouped(keys, [9, 9, 0]) == 2
    assert grouped([(1, 2), (2, 3)], [9, 9, 99]) == 2


def test_wide_gram_keeps_sqlite_projections_bounded():
    names = [f"x{i}" for i in range(62)]
    x = np.arange(3 * len(names), dtype=float).reshape(3, -1)
    with closing(sqlite3.connect(":memory:")) as con:
        pd.DataFrame(x, columns=names).to_sql("wide", con, index=False)
        d = design_matrix("~ " + " + ".join(names), con, table="wide")
        X = np.column_stack([np.ones(len(x)), x])
        ref = X.T @ X
        np.testing.assert_array_equal(d.crossprod(), ref)
        # Verify we did not try an oversized fused statement and retry after a database error.
        sql = [q for q in d._log if q.startswith("WITH b AS")]
        assert len(sql) == 2
        _, parts = _core.sql_fuse(sql, [[]] * len(sql), "sqlite")
        assert parts == [None, None]
        out = XtX.design_fuse(gram=lambda: d.crossprod(), total=lambda: d.sum())
        np.testing.assert_array_equal(out["gram"], ref)
        np.testing.assert_array_equal(out["total"], X.sum(axis=0))


@pytest.mark.parametrize("exponent", [600, -600])
def test_interaction_gram_respects_term_boundaries(exponent):
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute(f"CREATE TABLE d AS SELECT pow(2,{exponent}) AS x, pow(2,{-exponent}) AS z, 1 AS w")
        d = design_matrix("~ 0 + x:z", con, table="d")
        np.testing.assert_array_equal(d.crossprod(), [[1.]])
        out = XtX.design_fuse(gram=lambda: d.crossprod(), weighted=lambda: d.T @ (d.column("w")[:, None] * d))
        for result in out.values():
            np.testing.assert_array_equal(result, [[1.]])


def test_dense_enum_offsets_are_wide_enough():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        for n in (16, 17):
            con.execute(f"CREATE TYPE lev{n} AS ENUM (" + ",".join(f"'{i}'" for i in range(n)) + ")")
            con.execute(f"CREATE OR REPLACE TABLE d AS SELECT i::varchar::lev{n} AS f, "
                        f"i::varchar::lev{n} AS h FROM range({n}) t(i)")
            d = design_matrix("~ 0 + f:h", con, table="d")
            y = np.asarray(d @ np.arange(1., n*n + 1))
            np.testing.assert_array_equal(np.sort(y.ravel()), 1 + (n + 1) * np.arange(n))


def test_table_cap_after_a_merge_across_keys():
    # 8192 rows including the possible missing key. Sums never change grouping.
    source = " FROM (SELECT * FROM t) AS s WHERE TRUE"
    groups = "SELECT s.f AS __xtx_c1, COUNT(*) AS n" + source + " GROUP BY ALL"
    for n in (1023, 1024):
        sums = "SELECT " + ", ".join(f"COALESCE(SUM(s.x{i}), 0) AS a{i}" for i in range(n)) + source
        for queries in ([sums, groups, groups], [groups, groups, sums]):
            shared, parts = _core.sql_fuse(queries, [[8191]] * 3)
            assert sum(q is not None for q in shared) == 1
            assert parts[queries.index(sums)] is None
            assert parts.count(None) == 1

    # Folded minima need one NULL flag each. A grouped maximum and 511
    # minima fit in 1024 columns. A 512th minimum no longer fits.
    extrema = groups.replace("COUNT(*)", "MAX(CAST(s.y AS DOUBLE))")
    for n in (511, 512):
        minima = "SELECT " + ", ".join(f"MIN(CAST(s.x{i} AS DOUBLE)) AS a{i}" for i in range(n)) + source
        for queries in ([minima, extrema, extrema], [extrema, extrema, minima]):
            shared, parts = _core.sql_fuse(queries, [[8191]] * 3)
            assert sum(q is not None for q in shared) == 1
            assert parts.count(None) == (n == 512)
    # Bare sums also retain their original keys.
    bare = ", ".join(f"SUM(s.x{i}) AS a{i}" for i in range(512))
    _, parts = _core.sql_fuse(["SELECT " + bare + source, groups], [[8191], [8191]])
    assert parts == [None, None]


def test_volatile_inputs_are_not_replayed_on_a_split():
    names = [f"x{i}" for i in range(62)]
    with closing(sqlite3.connect(":memory:")) as con:
        pd.DataFrame(np.ones((2, len(names))), columns=names).to_sql("wide", con, index=False)
        D = design_matrix("~ " + " + ".join(names), con, table="wide")
        with pytest.raises(ValueError, match="several scans"):
            D.T @ (D.column("random()")[:, None] * D)
