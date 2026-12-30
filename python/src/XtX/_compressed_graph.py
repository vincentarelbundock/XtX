"""Block-wide compression of polynomial reductions on one remote design.

A term maps a sorted tuple of SQL operands to its cell-constant coefficient.
The first walk needs only the keys. After the grouped scan the same rules
evaluate coefficients, including predictions from earlier local solves.
"""
from __future__ import annotations

import numpy as np

from . import _core, _options
from ._graph import _map, _missing, _Node
from ._numpy import unwrap
from ._remote import RemoteDesign, RemoteTransposed, _quote
from ._remote_columns import RemoteColumn, RemoteColumnT
from ._remote_groups import RemoteGroups, RemoteGroupsT
from ._remote_scaled import RemoteScaled, RemoteScaledTransposed
from ._structure import kron_contrasts


class _Columns(tuple):
    """Several response polynomials kept separate until their reduction."""


class _Poly(dict):
    pass


def _parts(D):
    """The parts that have columns, for the cells: (cols (0-based), S (variable ids), strides, M (sorted names), C).

    C (combined levels x columns) is the Kronecker product of the contrasts of the factors of the term, the
    first factor varying fastest, in the columns of the term; (index map, columns) when every factor has one.
    """
    out = []
    Sv_, Mv_, st_, cnt_ = D._desc[7:11]
    for k, t in enumerate(D._structure.terms):
        if t.count == 0:
            continue
        fac = [c for c in t.components if c.kind == "f"]
        if len(fac) == 1 and fac[0].cmap is None:
            C = np.asfortranarray(fac[0].contrast, dtype=np.float64)  # (its contrast itself, not a copy)
        else:
            C = kron_contrasts(fac)
        out.append((list(range(t.off, t.off + t.count)), list(Sv_[k]), [float(s) for s in st_[k]],
                    sorted(Mv_[k]), C))
    return out


def _cell_design(D, df):
    """The design of the cells (the rows of the result `df` of the scan)."""
    parts = []
    for cols, S, strides, M, C in _parts(D):
        codes = [D._codes(j, df[f"__xtx_c{j}"]) for j in S]
        parts.append((cols, codes, strides, [np.ascontiguousarray(df[m].to_numpy(dtype=np.float64)) for m in M], C))
    return _core.cell_design(len(df), D.p, parts)


def _fail(op):
    raise NotImplementedError(f"design_fuse(compress=True) cannot compress {op}. Use compress=False.")


def _scale(a, b):
    if np.ndim(a) == 2 and np.ndim(b) == 1:
        b = b[:, None]
    if np.ndim(a) == 1 and np.ndim(b) == 2:
        a = a[:, None]
    return a * b


def _combine(a, b, op, plan):
    if isinstance(a, _Columns) or isinstance(b, _Columns):
        if isinstance(a, _Columns) and isinstance(b, _Columns):
            _fail("two matrix operands")
        if isinstance(a, _Columns):
            return _Columns(_combine(v, b, op, plan) for v in a)
        return _Columns(_combine(a, v, op, plan) for v in b)

    def terms(x):
        if isinstance(x, _Poly):
            return x
        if not plan and np.ndim(x) != 0:
            _fail("a non-scalar row operand")
        return {(): x}

    a, b = terms(a), terms(b)
    out = _Poly()
    if op == "multiply":
        for i, u in a.items():
            for j, v in b.items():
                key = tuple(sorted(i + j))
                if len(key) > 32 or len(out) >= 512:
                    _fail("a large polynomial")
                out[key] = 1 if plan else out.get(key, 0) + _scale(u, v)
    else:
        for key in a.keys() | b.keys():
            u, v = a.get(key, 0), b.get(key, 0)
            out[key] = 1 if plan else u + v if op == "add" else u - v
    return out


class _Cells:
    def __init__(self):
        self.design = None
        self.keys = {}
        self.moments = {(): "n"}
        self.plan = True
        self.X = 1

    def bind(self, d):
        d = unwrap(d)
        if self.design is not None and self.design is not d:
            _fail("multiple designs")
        self.design = d

    def operand(self, x):
        if isinstance(x, RemoteColumn):
            self.bind(x._design)
            if x._nodes:
                _fail("a joined column")
            if not x._vec:
                return _Columns(_Poly({(col,): 1}) for col in x._sql)
            return _Poly({(x._sql[0],): 1})
        if isinstance(x, RemoteDesign):
            self.bind(x)
            return _Poly({(): self.X})
        return x

    def total(self, p):
        if isinstance(p, _Columns):
            rows = [self.total(col) for col in p]
            return None if self.plan else np.column_stack(rows)
        if not isinstance(p, _Poly):
            _fail("a non-polynomial row operand")
        if self.plan:
            for key in p:
                self.moments.setdefault(key, f"m{len(self.moments)}")
            return None
        return sum(_scale(self.data[self.moments[k]].to_numpy(dtype=float), v) for k, v in p.items())

    def scan(self):
        d = self.design
        if d is None or getattr(d._con, "dialect", "duckdb") != "duckdb":
            _fail("this source (a DuckDB remote design is required)")
        # A frontend may expose unencoded predictors so levels can be learned
        # from this scan instead of a separate distinct query per factor.
        layout = getattr(d, "_cell_layout", None) if "_layout" not in vars(d) else None
        variables = layout[0] if layout else d._vars
        keys = []
        for v in variables:
            if v.kind == "factor":
                key, conv = d._group_key(v.col)
                keys.append(key if conv is None else _core.sql_text("fn", "text", [key]))
            elif layout:
                # The adapter guarantees direct numeric references. Preserve
                # integer keys for grouping, cast only after downloading cells.
                keys.append("s." + _quote(v.inputs)[0])
            else:
                keys.append(v.sql)
        keys.extend(self.keys)
        fields = [f"{key} AS k{i}" for i, key in enumerate(keys)]
        fields.append("count(*) AS n")
        for terms, name in self.moments.items():
            if terms:
                fields.append(f"sum({' * '.join(terms)}) AS {name}")
        # SQL SUM skips NULLs, whereas ordinary XtX products propagate them.
        checked = {f"({v.sql})" for v in variables if v.kind == "numeric"
                   and f"({v.sql}) IS NOT NULL" in d._filter}
        for i, col in enumerate(sorted({x for terms in self.moments for x in terms} - checked)):
            fields.append(f"count({col}) AS valid{i}")
        limit = _options.get("remote_compress_max")
        if not np.isfinite(limit) or limit < 1 or int(limit) != limit:
            raise ValueError("remote_compress_max must be a positive finite integer")
        limit = int(limit)
        sql = (f"SELECT {', '.join(fields)} FROM ({d._source}) AS s WHERE {d._filter}"
               f" GROUP BY ALL LIMIT {limit + 1}")
        df = self.data = d._query(sql)
        if len(df) > limit:
            raise ValueError("Too many cells for remote_compress_max. Use compress=False.")
        if not len(df) or not df.n.sum():
            _fail("an empty design")
        if any((df[c] != df.n).any() for c in df if c.startswith("valid")):
            _fail("missing row operands")
        if not np.isfinite(df[list(self.moments.values())].to_numpy(dtype=float)).all():
            _fail("non-finite cell moments")
        if layout:
            layout[1]({v.col: df[f"k{i}"].drop_duplicates().reset_index(drop=True) for i, v in enumerate(variables) if v.kind == "factor"})
        d._remember_n(int(df.n.sum()))
        for j, v in enumerate(d._vars, 1):
            i = next(i for i, var in enumerate(variables) if var is v)
            col = df[f"k{i}"]
            if v.kind == "factor":
                if col.isna().any():
                    _fail("missing factor levels")
                labels = col.astype(str)
                if col.dtype.kind == "b":
                    labels = labels.str.lower()
                if not labels.isin(v.texts).all():
                    _fail("unmatched factor levels")
                df[f"__xtx_c{j}"] = labels
            else:
                df[_core.sql_vnames([j], [1], [1])[0]] = col
        for i, key in enumerate(self.keys, len(variables)):
            col = df[f"k{i}"]
            if col.isna().any():
                _fail("missing cluster keys")
            self.keys[key] = np.unique(col, return_inverse=True)[1].reshape(-1)
        self.X = _cell_design(d, df)
        if not np.isfinite(self.X).all():
            _fail("non-finite predictors")
        self.plan = False

    def apply(self, node, args, kw):
        op = node.name.strip("_")
        a = args[0] if args else None
        b = args[1] if len(args) > 1 else None
        if any(isinstance(x, (RemoteScaled, RemoteScaledTransposed, RemoteGroups)) for x in args):
            _fail(op)
        if op == "row_count":
            self.bind(a)
            return None if self.plan else int(self.data.n.sum())
        if op == "column_stack" and isinstance(a, (list, tuple)):
            cols = _Columns(self.operand(x) for x in a)
            if not all(isinstance(x, _Poly) for x in cols):
                _fail("stacking non-vector operands")
            return cols
        if op == "matmul" and isinstance(a, RemoteColumnT):
            a = a._column
        if op == "matmul" and isinstance(a, (RemoteColumn, _Poly)):
            left, right = self.operand(a), self.operand(b)
            if isinstance(left, _Columns):
                _fail("a matrix left operand")
            rows = self.total(_combine(left, right, "multiply", self.plan))
            return None if self.plan else rows.sum(axis=0)
        if op == "matmul" and isinstance(a, RemoteGroupsT):
            self.bind(a.groups.design)
            key, conv = self.design._group_key(a.groups.key)
            if conv is not None:
                _fail("a cluster key requiring exact conversion")
            codes = self.keys.setdefault(key, None)
            rows = self.total(self.operand(b))
            if not self.plan:
                out = np.zeros((codes.max() + 1, *rows.shape[1:]))
                np.add.at(out, codes, rows)
                return out
            return None
        if op == "matmul" and isinstance(a, RemoteTransposed):
            self.bind(a.design)
            rows = self.total(self.operand(b))
            return None if self.plan else self.X.T @ rows
        if op == "matmul" and isinstance(a, RemoteDesign):
            self.bind(a)
            if not self.plan and np.ndim(b) != 1:
                _fail("a non-vector prediction")
            return _Poly({(): 1 if self.plan else self.X @ b})
        if op == "crossprod" and isinstance(a, RemoteDesign):
            self.bind(a)
            if len(args) != 1 or kw.keys() - {"weights"}:
                _fail("crossprod arguments")
            w = kw.get("weights")
            if isinstance(w, str):
                w = a.column(w)
            weights = self.total(_Poly({(): 1}) if w is None else self.operand(w))
            if not self.plan:
                if weights.ndim != 1:
                    _fail("matrix weights")
                return self.X.T @ (weights[:, None] * self.X)
            return None
        if any(isinstance(x, (RemoteDesign, RemoteColumn, _Poly, _Columns)) for x in args):
            if kw:
                _fail(op)
            a, b = self.operand(a), self.operand(b)
            if op in ("divide", "truediv", "true_divide") and isinstance(b, (int, float)) and np.isfinite(b) and b:
                return _combine(a, 1 / b, "multiply", self.plan)
            if op in ("multiply", "add", "subtract"):
                return _combine(a, b, op, self.plan)
            if op in ("pow", "power", "square", "negative", "neg"):
                if op in ("negative", "neg"):
                    return _combine(a, -1, "multiply", self.plan)
                exponent = 2 if op == "square" else b
                if not isinstance(exponent, (int, np.integer)) or not 0 <= exponent <= 32:
                    _fail("a non-polynomial power")
                out = _Poly({(): 1})
                for _ in range(exponent):
                    out = _combine(out, a, "multiply", self.plan)
                return out
            if op in ("sum", "mean") and len(args) == 1:
                rows = self.total(a)
                if not self.plan:
                    if rows.ndim != 1:
                        _fail("a matrix summary")
                    return rows.sum() / (self.data.n.sum() if op == "mean" else 1)
                return None
            _fail(op)
        if any(isinstance(x, (RemoteTransposed, RemoteColumnT, RemoteGroupsT)) for x in args):
            _fail(op)
        if not self.plan:
            # A plain Cholesky factor already gives the triangular system.
            # Do not run a second LU factorization on it.
            if node.fun is np.linalg.solve and len(args) == 2 and not kw:
                factor = node.args[0]
                transposed = isinstance(factor, _Node) and factor.name == "transpose"
                if transposed:
                    factor = factor.args[0]
                if (isinstance(factor, _Node) and factor.fun is np.linalg.cholesky
                        and not factor.kw and a.ndim == 2 and a.dtype == np.float64
                        and isinstance(b, np.ndarray) and b.ndim in (1, 2)
                        and np.array_equal(a, np.triu(a) if transposed else np.tril(a))):
                    from scipy.linalg import solve_triangular

                    return solve_triangular(a, b, lower=not transposed)
            return node.fun(*args, **kw)
        return None


def compute(graph, value, stages, roots):
    cells = _Cells()
    live = [n for n, s in zip(graph.nodes, stages) if s >= 0 and n.value is _missing]
    if not live:
        return _map(value, lambda n: n.value)
    for plan in (True, False):
        values = {}

        def read(n, values=values):
            return values.get(n.index, n.value)

        for n in live:
            args, kw = _map((n.args, n.kw), read)
            values[n.index] = cells.apply(n, args, kw)
            if n.index in roots and isinstance(values[n.index], (_Poly, _Columns)):
                _fail("individual row outputs")
        if plan:
            cells.scan()
    for n in live:
        if not isinstance(values[n.index], (_Poly, _Columns)):
            n.value = values[n.index]
    return _map(value, lambda n: n.value)
