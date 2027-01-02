"""Remote designs: the rows stay in DuckDB.

``model_matrix(formula, con, materializer=XtX.FormulaicMaterializer,
materializer_params={"table": "d"})`` returns a :class:`RemoteDesign`: the model matrix of ``formula`` on the rows of a table
in a DuckDB connection, never formed and never read.  Its products are
computed by the database, which sends back sums by cell of the factors'
levels (``GROUP BY``), and by the C core, which turns them into the products
with the contrasts.  It is the Python side of the remote designs of the R
package: the SQL statements come from the same generator in the C core
(``core/sql.c``) and the assembly from the same code (``core/assemble.c``).

Levels.  One query per categorical variable, over the rows used.
The first grouping also counts the rows in each level.
Levels are ordered by formulaic itself: the distinct values are
given to formulaic's own encoder as a small data frame, so the levels, the
reference level, the contrasts and the column names are those formulaic
gives for the whole table loaded with ``con.sql(...).df()`` (sorted values
for text, booleans and integers; the type's own order for an ENUM, as
pandas keeps the categories of a categorical column).

Numeric expressions.  A numeric factor of the formula is translated to SQL
with the rules of the R package: ``+ - * / **`` (and unary ``+ -``),
``log``, ``exp``, ``sqrt``, ``abs`` (also as ``np.log`` ...), ``I()``,
parentheses and numeric constants.  ``log`` is R's at zero and below
(``-Inf`` at 0, ``NaN`` under 0).  Anything else raises
``NotImplementedError``.  Only the database evaluates them (the structure
of the design is found without their values), so the bare names work as
well, ``sqrt(x)`` included, which formulaic does not know in memory.
Rows with a missing value (NULL or NaN) in any variable of the formula
are dropped (``na = "omit"``), as the in-memory design does.  The response
of the formula, which must be numeric, is a :class:`RemoteColumn`; the ``y``
of ``D.T @ y`` is such a column, a column of the table or a SQL expression
over its columns.

duckdb is an optional dependency (``pip install XtX[remote]``).
"""

from __future__ import annotations


import ast
import itertools
import re
import threading
from collections import deque
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable

import numpy as np

from . import _core
from ._design import _reduction_axis
from ._groups import GroupStatistics, _na_msg
from ._remote_dialects import dialect_of, driver_error
from ._remote_groups import _labels
from ._remote_source import _drop_unused, in_turn
from ._numpy import unwrap
from ._optional import F, pd
from ._structure import Structure

_INT_NUMERIC = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER",
                "UBIGINT", "UHUGEINT")
_FLOAT_NUMERIC = ("FLOAT", "DOUBLE", "DECIMAL", "REAL")

# The most cells of a table the core builds before adding cell by cell
# (0: the core's own cap, that of the in-memory kernels).
_CELL_CAP = 0.0

# Does a design keep the statements it sends? For the tests: a design that lives long would keep them all.
_LOG_SQL = False


def is_connection(x: Any) -> bool:
    """Is `x` a DuckDB connection (without importing duckdb)?"""
    t = type(x)
    return t.__name__ == "DuckDBPyConnection" and hasattr(x, "execute") and hasattr(x, "cursor")


def _quote(names: list[str]) -> list[str]:
    return _core.sql_quote(names)


def _group_sums(ug: Any, keys: Any, m: np.ndarray) -> np.ndarray:
    """The sums of `m` within the groups `ug`, by the keys of its rows."""
    out = np.zeros(len(ug))
    np.add.at(out, ug.get_indexer(keys), m)
    return out


def _no_nul(s: Any, what: str) -> Any:
    """`s`, refused if a string with an embedded NUL: DuckDB's parser and the C core would end the name or the SQL
    there, on another column or statement."""
    if isinstance(s, str) and "\0" in s:
        raise ValueError(f"`{what}` has an embedded null character.")
    return s


# ----------------------------------------------------------------------------
# SQL of numeric expressions (the rules of xtx_sql_num() in r/R/remote_sql.R)
# ----------------------------------------------------------------------------


def _sql_double(x: float) -> str:
    """A numeric constant, exactly (the string is parsed with correct rounding)."""
    return _core.sql_text("constants", None, [float(x)])


def _sql_fn(name: str, *args: str) -> str:
    """A function of SQL expressions, as the core writes it (xtx_sql_fn() in core/sqltext.c)."""
    return _core.sql_text("fn", name, args)


def _sql_column(name: str) -> str:
    """A column of the source, by its name."""
    return _sql_fn("column", name)


def _sql_compare(op: str, a: str, b: str) -> str:
    """A comparison of NumPy: a missing value is NaN, which is unequal to every value and neither less nor greater
    (XTX_SQL_NEVER of xtx_sql_condition() in core/sqltext.c)."""
    return _core.sql_text("condition", op, a, True, b, True, 2)


class _Untranslatable(NotImplementedError):
    pass


class _NoColumn(ValueError):
    """A name that is not a column, most often misspelt: the message says only that."""

    def __init__(self, name: str):
        super().__init__(f"The remote data has no column `{name}`.")


def _check_text(s: str, what: str, types: dict[str, str]) -> None:
    """A string of the caller that names a column, or is SQL text: a bare name is a column, as in a formula."""
    _no_nul(s, what)
    if s.isidentifier() and s not in types:
        raise _NoColumn(s)


def _in_memory(what: str) -> NotImplementedError:
    return NotImplementedError(f"{what} needs the rows in memory, and a remote design keeps them in the database; "
                               "build the design from a data frame instead.")


class _RemoteRows:
    """What the remote designs share: RemoteDesign, and RemoteScaled for one whose rows are scaled.

    Every other module reads a remote design, whichever it is, by `_base`, the RemoteDesign that holds the data and
    runs the queries, and `_s`, the scale of its rows (a column of `_base`), or None.  What neither supports has
    errors of its own (xtx#jqyb): the dense matrix, positional subsets, sparse conversion and arithmetic between
    designs."""

    _base: "RemoteDesign"
    _s: Any = None

    __iter__ = None
    __array_ufunc__ = None  # (`arr * D` raises: an array has no row alignment with the remote rows)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.p)

    @property
    def T(self) -> "RemoteTransposed":
        """The transposed design: ``D.T @ y`` is X'y."""
        return RemoteTransposed(self)

    def __mul__(self, s: Any):
        """``D * s`` (and ``s * D``): the design with row i scaled by ``s[i]``, ``s`` a number or a one-column
        :class:`~XtX._remote_columns.RemoteColumn` of this design: a :class:`~XtX._remote_scaled.RemoteScaled`,
        whose products are those of the scaled matrix (nothing is read here)."""
        from ._remote_scaled import scaled

        return scaled(self, s, "*")

    __rmul__ = __mul__

    def __truediv__(self, s: Any):
        """Divide by a row scale, or entrywise by matching remote columns."""
        from ._remote_columns import RemoteColumn
        from ._remote_scaled import scaled

        if isinstance(s, RemoteColumn) and s.k > 1:
            return self._arithmetic("/", s)
        return scaled(self, s, "/")

    def __neg__(self):
        from ._remote_scaled import scaled

        return scaled(self, -1.0, "*")

    def __pos__(self):
        return self

    def crossprod(self, other: Any = None, *, weights: Any = None, by: Any = None) -> np.ndarray:
        """X'X, or X' diag(weights) X with ``weights`` a column or SQL expression of the table (or a column of the
        design): p x p. On scaled rows, ``s * D``, that is X' diag(s^2 weights) X.

        R's ``crossprod(D, w)`` (X'w, p values) is ``D.T @ w`` here; R's ``crossprod(D, weights = "w")`` is
        ``D.crossprod(weights=w)``. The cross-Gram of two remote designs (``other``) and the Gram matrices per
        group (``by``) are available for designs in memory only: they raise ``NotImplementedError``.

        Do not solve with X'X for columns that are nearly collinear, such as a year and its square: the coefficients
        keep few digits, fewer on more rows. Use ``XtX.qr(D).coef(y)``, which centers the variables in the database, or
        center the variable first (the year less 2000, and the square of that).
        """
        _remote_gram_args(self, other, by)
        return self._base._moments([], self._weights(weights), True, scale=self._s)["xtx"]

    def _remote_quad(self, V: Any):
        from ._remote_columns import quadratic_column

        return quadratic_column(self._base, V, self._s)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise _in_memory("np.asarray()")

    def __getitem__(self, key: Any) -> Any:
        raise NotImplementedError("A remote design selects rows by a condition, `D.filter(D.column(\"x\") > 0)`, "
                                  "not by position, and does not select columns.")

    def to_sparse(self, format: str = "csc"):
        """Not available on a remote design, whose rows stay in the database (see :meth:`XtX.Design.to_sparse`)."""
        raise _in_memory("to_sparse()")

    def _arithmetic(self, op: str, other: Any, reflected: bool = False) -> Any:
        """``D - Z`` and the like, Z columns of the design: a lazy column with the columns of the result."""
        from ._remote_columns import RemoteColumn, design_columns

        if not isinstance(other, RemoteColumn):
            raise NotImplementedError("Arithmetic between designs needs designs in memory, not remote ones; `+` and "
                                      "`-` of a remote design take columns of that design.")
        if not other._vec and other.k != self.p:
            raise ValueError(f"The design has {self.p} columns, and the operand {other.k}.")
        X = design_columns(self)
        return X._binary(op, other, X) if reflected else X._binary(op, X, other)

    def __add__(self, other: Any) -> Any:
        return self._arithmetic("+", other)

    def __radd__(self, other: Any) -> Any:
        return self._arithmetic("+", other, True)

    def __sub__(self, other: Any) -> Any:
        return self._arithmetic("-", other)

    def __rsub__(self, other: Any) -> Any:
        return self._arithmetic("-", other, True)


def _responses(y: Any) -> tuple[list, bool]:
    """The columns that `y` names, one by one, and whether it is a single one: a column of the table or SQL text (a
    string), a column of the design (each column of a matrix column), or a list of them."""
    from ._remote_columns import RemoteColumn

    if isinstance(y, RemoteColumn):
        return [y[:, j] for j in range(y.k)], y._vec
    return ([y], True) if isinstance(y, str) else (list(y), False)


class RemoteTransposed:
    """X' of a remote design, scaled or not: ``D.T @ y``."""

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise _in_memory("np.asarray()")

    def __init__(self, design: _RemoteRows):
        self.design = design

    @property
    def shape(self) -> tuple[int, int]:
        return self.design.shape[::-1]

    def __matmul__(self, y: Any) -> np.ndarray:
        D = self.design
        other = unwrap(y)
        if other is D:
            return D.crossprod()
        if isinstance(other, _RemoteRows) and other._base is D._base:
            # One scale on each side. A single scaled operand must
            # contribute its weight once, including its sign.
            w = other._s if D._s is None else D._s if other._s is None else D._s * other._s
            return D._base.crossprod(weights=w)
        ys, vec = _responses(y)
        if not ys:
            raise ValueError("`y` must name at least one column or SQL expression.")
        out = D._base._moments(ys, D._s, False, response_gram=False)["xty"]
        return out[:, 0] if vec else out


def _unquote(expr: str, types: dict[str, str]) -> tuple[str, dict[str, str]]:
    """The backticked names of an expression (formulaic's `my col`) as Python identifiers, none a column or a
    word of the expression: the expression, and the name each identifier stands for."""
    aliases: dict[str, str] = {}

    def sub(m: Any) -> str:
        i = 0
        while (nm := f"_xtx_bq{i}") in types or nm in expr or nm in aliases:
            i += 1
        aliases[nm] = m.group(1)
        return f" {nm} "

    # (stripped: a leading space is an indentation to the parser)
    return (re.sub(r"`([^`]*)`", sub, expr).strip() if "`" in expr else expr), aliases


class _Translator:
    """A numeric expression of the formula as SQL over the columns of `s`."""

    def __init__(self, types: dict[str, str], duckdb: bool):
        self.types, self.duckdb = types, duckdb
        self.columns: list[str] = []  # the columns the expression reads
        self.aliases: dict[str, str] = {}  # backticked names (_unquote())

    def __call__(self, expr: str) -> str:
        try:
            e, self.aliases = _unquote(expr.strip(), self.types)
            tree = ast.parse(e, mode="eval")
        except SyntaxError as e:
            raise _Untranslatable(f"`{expr}` is not a Python expression: {e}") from None
        try:
            return self.tr(tree.body)
        except _Untranslatable as e:
            raise NotImplementedError(
                f"`{expr}` has no SQL translation for a remote design: {e}. Remote designs support "
                "numeric columns, + - * / **, log, exp, sqrt, abs (also np.log ...), I() and numeric "
                "constants; use a bare column or C(column) with literal levels and Formulaic contrasts.") from None

    def numeric_column(self, name: str) -> str:
        ty = self.types.get(name)
        if ty is None:
            raise _NoColumn(name)
        if not (ty.split("(")[0] in _INT_NUMERIC + _FLOAT_NUMERIC or ty == "BOOLEAN"):
            raise _Untranslatable(f"column `{name}` is not numeric ({ty})")
        if name not in self.columns:
            self.columns.append(name)
        return _sql_fn("double", _sql_column(name))

    def tr(self, e: ast.AST) -> str:
        if isinstance(e, ast.Name):
            return self.numeric_column(self.aliases.get(e.id, e.id))
        if isinstance(e, ast.Constant):
            if isinstance(e.value, bool) or not isinstance(e.value, (int, float)):
                raise _Untranslatable("a constant that is not a number")
            if e.value != e.value:
                raise _Untranslatable("a missing constant")
            return _sql_double(e.value)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, (ast.UAdd, ast.USub)):
            return "(%s%s)" % ("+" if isinstance(e.op, ast.UAdd) else "-", self.tr(e.operand))
        if isinstance(e, ast.BinOp):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(e.op))
            if op:
                return "(%s %s %s)" % (self.tr(e.left), op, self.tr(e.right))
            if isinstance(e.op, ast.Pow):
                return _sql_fn("power", self.tr(e.left), self.tr(e.right))
            raise _Untranslatable("an operator that has no translation")
        if isinstance(e, ast.Call):
            fn = e.func
            name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name)
                and fn.value.id in ("np", "numpy") else None)
            if name is None or e.keywords or len(e.args) != 1 or isinstance(e.args[0], ast.Starred):
                raise _Untranslatable("a call with no translation")
            if name == "I" and isinstance(fn, ast.Name):
                return "(%s)" % self.tr(e.args[0])
            if name == "log" and self.duckdb:  # (a nested operand is computed once)
                return _core.sql_text("fn_once", name, [self.tr(e.args[0])])
            if name in ("log", "exp", "sqrt", "abs"):
                return _sql_fn(name, self.tr(e.args[0]))
            raise _Untranslatable(f"{name}() has no translation")
        raise _Untranslatable("an unsupported expression")


# ----------------------------------------------------------------------------
# The design
# ----------------------------------------------------------------------------


@dataclass
class _Var:
    kind: str  # "factor" or "numeric"
    expr: str
    col: str | None = None  # the source column of a factor
    coltype: int = 0  # 0 other, 2 text or ENUM
    sql: str | None = None  # a numeric variable
    levels: list = field(default_factory=list)
    texts: list = field(default_factory=list)  # the key of each level, as the database prints it
    inputs: list = field(default_factory=list)  # the columns a numeric variable reads (as translated)
    fixed_levels: bool = False


@dataclass
class _Cells:
    """The rows of one grouping set of a result: their keys, their positions, and the codes of their factors."""

    keys: Any
    rows: Any
    codes: dict = field(default_factory=dict)


def _binary_key(duckdb: bool, ty: str) -> bool:
    """Only DuckDB VARCHAR takes COLLATE. SQLite and other dialects handle text in dialect.c."""
    return duckdb and ty == "VARCHAR"


def _exact_key(ty: str):
    """For a group key of type `ty` whose values a pandas frame from DuckDB cannot hold exactly (HUGEINT,
    UHUGEINT, DECIMAL of more than 15 digits: float64, or no conversion), the conversion of its text back to
    exact values (int, or Decimal for a scale); None for the other types."""
    import re
    from decimal import Decimal

    base = ty.strip().upper()
    if base in ("HUGEINT", "UHUGEINT"):
        scale = 0
    else:
        m = re.fullmatch(r"DECIMAL\((\d+),\s*(\d+)\)", base)
        if m is None or int(m.group(1)) <= 15:
            return None
        scale = int(m.group(2))
    num = int if scale == 0 else Decimal
    return lambda v: None if v is None or (isinstance(v, float) and v != v) else num(v)


def _check_numeric(name: str, types: dict[str, str]) -> None:
    """A column that is read as numbers.  (Some databases cast a text to 0, and a date to its year.)"""
    if _colkind(types[name]) not in ("int", "float", "bool"):
        raise ValueError(f"column `{name}` is not numeric ({types[name]}).")


def _colkind(ty: str) -> str:
    base = ty.split("(")[0]
    if base == "VARCHAR" or base == "ENUM":
        return "text"
    if base == "BOOLEAN":
        return "bool"
    if base in _INT_NUMERIC:
        return "int"
    if base in _FLOAT_NUMERIC:
        return "float"
    return "other"


class RemoteDesign(_RemoteRows):
    """A model matrix whose rows are in a database or in Parquet files.

    Built from a formula with ``materializer=XtX.FormulaicMaterializer`` when the data are a DuckDB relation
    (``con.table("d")``), a connection to DuckDB or another database (with
    ``materializer_params={"table": name}``) or paths of Parquet files.  The matrix is never formed: the database sums, by cell of the factors' levels, the
    products that are needed, and the C core assembles them into

    * ``D.crossprod(weights=None)``: X'WX (p x p);
    * ``D.T @ y``: X'y, with ``y`` a column or a SQL expression of the table
      (a string), a column of the design (``D @ b``, ``D.column("y") - D @ b``: a :class:`RemoteColumn`), or a
      list of them (p x K);
    * ``D.sum(weights=None)``, ``D.mean(weights=None)`` and
      ``design_statistic(D, "sum" | "mean", by=..., weights=...)``: column sums,
      also within the values of a column (or SQL expression) ``by``.
    * ``XtX.design_reduce(D, FUN, ...)``: a function of the design and columns in memory, a batch of rows at a time.
    * ``XtX.design_groups(D, "g")``: a reusable grouping by a column (a :class:`RemoteGroups`), for
      ``design_statistic(D, by=g)``, ``g.T @ D``, ``g.T @ y``, ``g @ values`` and ``g1.T @ g2``.
    * :func:`XtX.qr`: least squares with the pivoting of ``lm()``; fitted values and residuals are lazy columns.
    * ``D - Z`` and ``D + Z``, Z a :class:`RemoteColumn` with p columns (or one): the columns of the design minus or
      plus Z, a lazy column; :func:`XtX.column_stack` puts the design and columns side by side.

    ``weights`` is, like ``y``, a column or SQL expression of the
    table, or a column of the design (one value per row, for instance
    weights computed from residuals: ``w = 1 / (1 + abs(D.column("y") - D @ b))``).  A
    column of another design raises an error.  Every product reads the table again.  Rows with a missing
    value in a variable of the formula are left out (``na = "omit"``); a
    missing ``y`` or weight gives NaN, as in R.  Rows are selected by a condition, ``D.filter(D.column("x") > 0)``,
    and scaled by a number or a column of the design, ``s * D`` (see :class:`~XtX._remote_scaled.RemoteScaled`).
    Not supported, unlike the in-memory :class:`Design` (each raises ``NotImplementedError``): row and column
    selection by position, ``design_finite()``, arithmetic between designs, and anything that
    needs the rows themselves, such as ``np.asarray(D)`` and ``to_sparse()``.

    Trusted input: a string that is exactly the name of a column is that column, quoted as an identifier whatever
    characters it holds.  A single name that is not a column is an error, also when only the case differs.  Any other
    string (``y``, ``weights``, ``by``, ``z``, and ``D.column()`` when it has no
    translation) is SQL, run as given with the rights of the connection.  Pass SQL only from sources you trust.

    Attributes
    ----------
    n, p : int
        The rows used (those with no missing variable) and the columns.
        Products and level queries cache the number of rows. Asking for ``n``
        before it is known sends one count query.
    columns : list of str
        The column names, those of formulaic's matrix.
    model_spec : formulaic.ModelSpec
        The same design on new data in a data frame: ``D.model_spec.get_model_matrix(data)``.
    """

    def __init__(self, con: Any, source: str, types: dict[str, str], layout: Callable,
                 filt: str, log: Any, pending_levels: bool):
        self._held: tuple = ()  # what has the temporary tables that the source reads
        self._con, self._source, self._types = con, source, types
        self._lock = threading.RLock()  # (of the layout: an engine serves several threads at a time)
        self._dialect = dialect_of(con)
        self._duckdb = self._dialect == "duckdb"
        self._filter, self._log = filt, log
        self._load_layout = layout
        self._pending_levels = pending_levels
        self._n: int | None = None

    @cached_property
    def _layout(self):
        """Resolve levels only when a product or the column layout needs them."""
        with self._lock:
            if "_layout" in self.__dict__:  # (another thread asked first)
                return self.__dict__["_layout"]
            structure, variables, ids, count = self._load_layout()
            if count is not None:
                self._remember_n(count)
            self.__dict__["_layout"] = out = structure, variables, ids
            del self._load_layout  # (it can refer to the design)
            self._pending_levels = False
            return out

    @property
    def _structure(self) -> Structure:
        return self._layout[0]

    @property
    def _vars(self) -> list[_Var]:
        return self._layout[1]

    @property
    def _ids(self) -> dict[int, int]:
        return self._layout[2]

    @property
    def p(self) -> int:
        return len(self._structure.names)

    @cached_property
    def columns(self) -> list[str]:
        return list(self._structure.names)

    @property
    def model_spec(self):
        return self._structure.spec

    # -- the description the generator and the assembly read -------------------
    def _sql_var_type(self, v: _Var) -> int:
        # DuckDB fixed-point values have at most 38 digits. Only a direct
        # cast carries this range guarantee through to a pairwise product.
        from ._remote_source import RelationConnection
        if v.kind == "factor" and _binary_key(self._duckdb, self._types[v.col]):
            return 4  # XTX_SQL_COL_BINARY
        if v.kind == "factor" and self._duckdb and self._types[v.col] in _INT_NUMERIC:
            return 5  # XTX_SQL_COL_INTEGER
        if (v.kind == "numeric" and len(v.inputs) == 1 and
                (is_connection(self._con) or isinstance(self._con, RelationConnection))):
            name = v.inputs[0]
            ty = self._types.get(name, "")
            if ty in _INT_NUMERIC or ty == "BOOLEAN" or ty.startswith("DECIMAL("):
                if v.sql == _Translator(self._types, self._duckdb).numeric_column(name):
                    return 3  # XTX_SQL_COL_BOUNDED
        return v.coltype

    @cached_property
    def _desc(self) -> tuple:
        return self._description[1]

    @cached_property
    def _terms(self):
        return self._description[0]

    @cached_property
    def _description(self) -> tuple:
        S = self._structure
        terms, parts = [], []
        for t in S.terms:
            kind, var, size, fnc, cms, Sv, Mv, strides = [], [], [], [], [], [], [], []
            stride = 1.0
            for c in t.components:
                if c.kind == "f":
                    kind.append(0)
                    size.append(c.nrc)
                    fnc.append(len(c.names))
                    cms.append(c.core_contrast() if c.cmap is not None
                               else np.asfortranarray(c.contrast, dtype=np.float64))
                    Sv.append(self._ids[c.var])
                    strides.append(stride)
                    stride *= c.nrc
                else:
                    kind.append(1)
                    size.append(1)
                    fnc.append(1)
                    cms.append(None)
                    Mv.append(_core.sql_vnames([self._ids[c.var]], [1], [1])[0])
                var.append(self._ids[c.var] - 1)
            terms.append((t.off, t.count, kind, var, size, fnc, cms if kind else None, None))
            parts.append((Sv, Mv, strides, t.count))
        vs = self._vars
        return terms, (
            self._source, self._filter,
            [1 if v.kind == "factor" else 3 for v in vs],
            [v.col for v in vs], [self._sql_var_type(v) for v in vs], [len(v.levels) for v in vs],
            [[v.sql] if v.kind == "numeric" else None for v in vs],
            [p[0] for p in parts], [p[1] for p in parts], [p[2] for p in parts], [p[3] for p in parts])

    # -- the database ------------------------------------------------------------
    def _remember_n(self, count: int) -> None:
        """Reuse the count of an ordinary product. Another count than before: these are not the same rows."""
        if self._n is not None and int(count) != self._n:
            raise RuntimeError(
                f"The remote data gave {int(count):,} rows, and {self._n:,} before: it changed, or its source gives "
                "other rows each time it is read. Build the design again, on a table.")
        if self._n is None:
            self._n = int(count)

    @property
    def n(self) -> int:
        if self._n is None:
            df = self._query(_core.sql_text("count", self._source, self._filter))
            self._remember_n(df["n"].iloc[0])
        return self._n

    def _query(self, sql: str) -> pd.DataFrame:
        self._log.append(sql)
        try:
            with in_turn(self._con):
                _drop_unused(self._con)
                frame = self._con.execute(sql).df()
        except Exception as e:
            text = str(driver_error(e))
            # The database refuses a missing group key that only it reads, in a join or a product.
            key = re.search("the grouping variable `(.*)` has missing values", text, re.DOTALL)
            if key is not None:
                raise ValueError(_na_msg(key[1])) from e
            # And D @ b a level that the design does not know (xtx_sqlpred_strict() in core/xtx_core.h).
            new = re.search("new level of `(.*?)`: (.*?)[\"']? *$", text, re.MULTILINE)  # (some quote the message)
            if new is not None:
                raise ValueError(_changed_msg(new[1], new[2])) from e
            if re.search(r"exp\(1001\)", text, re.IGNORECASE):  # (MySQL and MariaDB)
                raise ValueError("A factor has a value that is not one of its levels: " + _CHANGED) from e
            raise
        return frame

    def _nodes(self, *xs: Any) -> tuple:
        """The nodes (the products and joins) that the lazy columns among `xs` name, which a scan reads on top of the
        source of the design."""
        from ._remote_columns import RemoteColumn, _merge_nodes

        nodes: tuple = ()
        for x in xs:
            if isinstance(x, RemoteColumn):
                if x._design is not self:
                    raise ValueError("A column of another remote design cannot be used here (a subset or a design made "
                                     "again from the same data is another design: make the column again on this one).")
                nodes = _merge_nodes(nodes, x._nodes)
        return nodes

    def _desc_for(self, sql: str, nodes: tuple) -> tuple:
        """The description with the source extended by the nodes of the lazy columns in use that `sql` names."""
        if not nodes:
            return self._desc
        from ._remote_columns import _nodes_used, _render_nodes

        src = _render_nodes(self._source, _nodes_used(nodes, sql))
        return (src,) + tuple(self._desc[1:])

    def _expr(self, x: Any, what: str) -> str:
        """A column name or SQL expression of the table (or a lazy column of the design), as SQL over the source
        `s`."""
        from ._remote_columns import RemoteColumn

        if isinstance(x, RemoteColumn):
            if x._design is not self:
                raise ValueError(f"`{what}` is a column of another remote design.")
            if x.k != 1:
                raise ValueError(f"`{what}` must be one column, not {x.k}.")
            if what == "by" and x._key is not None:  # (SQL text, of its own type, as a key)
                return x._key
            return x._sql[0]
        if not isinstance(x, str):
            raise TypeError(f"`{what}` must be a column of the table, a SQL expression of its columns (a string) or a "
                            "column of the design.")
        _check_text(x, what, self._types)
        if x not in self._types:
            return x
        if what not in ("by", "input"):
            _check_numeric(x, self._types)
        return _sql_column(x)

    def _group_key(self, x: Any) -> tuple[str, Any]:
        """The SQL of a group key and, for a type that a frame cannot hold exactly, the conversion of the text of its
        values (_exact_key()): the statements group by the key, and return and join its text."""
        sql = self._expr(x, "by")
        ty = self._types.get(x, "") if isinstance(x, str) else ""
        if self._duckdb and not ty and (isinstance(x, str) or x._key is not None):
            # Bind raw SQL as a lazy relation. Its type is known before fetching any rows.
            from ._remote_source import RelationConnection

            query = _core.sql_text("rows", self._source, "TRUE", [sql], None, 0)
            bind = self._con.execute if isinstance(self._con, RelationConnection) else self._con.sql
            with in_turn(self._con):
                ty = str(bind(query).types[0])
            if ty == "VARCHAR":
                return _sql_fn("binary_text", sql), None
        if _binary_key(self._duckdb, ty):
            return f'{sql} COLLATE "binary"', None
        return sql, _exact_key(ty)

    @staticmethod
    def _keys_exact(df: pd.DataFrame, conv: Any) -> pd.DataFrame:
        """The group keys of a result as exact values, when the key is grouped by its text (_exact_key())."""
        if conv is not None and "__xtx_g" in df.columns:
            df["__xtx_g"] = pd.Series([conv(v) for v in df["__xtx_g"]], index=df.index, dtype=object)
        return df

    def _scan(self, op: str, req: tuple, nodes: tuple = (), conv: Any = None, guard: bool = False):
        """Plan and run the statements of a request: returns a getter of (cells, sums) by item id (0-based)."""
        base, sqls, masks, items, roles, sets = _core.sql_request(
            self._desc_for(repr(req), nodes), op, req, self._dialect, guard)
        if (len(sqls) > 1 or guard) and _core.sql_volatile(base, []):
            raise ValueError("This operation needs several scans and a SQL expression can change between them. "
                             "Store its values in a column first.")
        results = []
        for sql in sqls:
            df = self._query(sql)
            # The keys, then the sums. (A NaN sum stays NaN; that of no rows is already 0 in SQL.)
            keys = [nm for nm in df.columns if not nm.startswith("__xtx_m")]
            sums = df.iloc[:, len(keys):].to_numpy(dtype=np.float64, na_value=np.nan)
            results.append((self._keys_exact(df[keys], conv), sums.T))
        cache: dict[tuple[int, int], _Cells] = {}

        def get(i: int):
            stmt, col, owner = items[i]
            keys, sums = results[stmt]
            if (stmt, owner) not in cache:
                rows = keys["__xtx_gs"].to_numpy() == masks[stmt][owner - 1] if masks[stmt] else slice(None)
                cache[stmt, owner] = _Cells(keys[rows], rows)
            cells = cache[stmt, owner]
            return cells, np.ascontiguousarray(sums[col - 1][cells.rows])

        for i, (role, _, _) in enumerate(roles):
            if role == 11 and get(i)[1].sum() > 0:  # (a value too large or too small for plain products)
                return self._scan(op, req, nodes, conv, guard=True)
        return base, roles, sets, get

    def _codes(self, j: int, keys: pd.Series) -> np.ndarray:
        """The keys of variable j (from 1) as codes (1-based; 0: missing)."""
        v = self._vars[j - 1]
        codes = pd.Index(v.texts, dtype=object).get_indexer(keys.astype(object))
        unknown = (codes < 0) & keys.notna().to_numpy()
        if unknown.any():
            raise ValueError(_changed_msg(v.col, keys[unknown].iloc[0]))
        return np.ascontiguousarray(codes.astype(np.int32) + 1)

    def _item(self, cells, U, m, t1, t2=-1, k=0, grp=None):
        for j in U:
            if j not in cells.codes:
                cells.codes[j] = self._codes(j, cells.keys[f"__xtx_c{j}"])
        vars_, codes = [j - 1 for j in U], [cells.codes[j] for j in U]
        return (t1, 0, max(t2, 0), 0, k, vars_, codes, grp, m)

    # -- products ---------------------------------------------------------------
    def _moments(self, ys: list, w: Any, gram: bool, *, response_gram: bool = True, scale: Any = None, wy: Any = None):
        nodes = self._nodes(*ys, w, scale, wy)
        ys = [self._expr(y, "y") for y in ys]
        w = None if w is None else self._expr(w, "w")
        scale = None if scale is None else self._expr(scale, "scale")
        wy = None if wy is None else self._expr(wy, "scale")
        K = len(ys)
        _, roles, sets, get = self._scan("moments", (ys, w, wy, gram, False, response_gram, scale), nodes)
        gitems, xitems, ymiss = [], [], []
        sw, naw = 0.0, False
        yty = np.zeros((K, K)) if response_gram and K else None
        for i, (role, a, b) in enumerate(roles):
            cells, m = get(i)
            if role == 1:
                self._remember_n(m.sum())
            elif role == 2:
                sw = m.sum()
            elif role == 3:
                naw = m.sum() > 0
            elif role == 4 and m.sum() > 0:
                ymiss.append(a - 1)
            elif role == 7:
                gitems.append(self._item(cells, sets[i], m, a - 1, b - 1))
            elif role == 8:
                xitems.append(self._item(cells, sets[i], m, a - 1, k=b - 1))
            elif role == 9:
                yty[a - 1, b - 1] = yty[b - 1, a - 1] = m.sum()
        out = {"xtx": None, "xty": None, "yty": yty}
        if gram:
            out["xtx"] = _core.remote_gram(self._terms, gitems, self.p, len(self._vars), _CELL_CAP)[0]
        if K:
            out["xty"] = _core.remote_xty(self._terms, xitems, self.p, len(self._vars), K, _CELL_CAP)[0]
            out["xty"][:, ymiss] = np.nan
        if yty is not None:
            yty[ymiss] = yty[:, ymiss] = np.nan
        if naw:  # (a missing weight makes every product missing)
            for a in out.values():
                if a is not None:
                    a[:] = np.nan
        return out | {"sumw": np.nan if naw else sw}

    def _colsums(self, group: Any, w: Any, mean: bool, scale: Any = None):
        """Sums or means of the columns, with the weights `w` and the rows multiplied by `scale`."""
        nodes = self._nodes(group, w, scale)
        scale = None if scale is None else self._expr(scale, "scale")
        grouped = group is not None
        g, conv = self._group_key(group) if grouped else (None, None)
        if conv is not None:  # (a scan returns what it groups by)
            g = _core.sql_text("fn", "text", [g])
        return self._colsums_by(g, w, mean, nodes, conv, scale=scale, name=group if isinstance(group, str) else "by")

    def _colsums_by(self, g: str | None, w: Any, mean: bool, nodes: tuple, conv: Any = None, *, diagonal: bool = False, scale: str | None = None,
                    name: str = "by"):
        grouped = g is not None
        w = None if w is None else self._expr(w, "w")
        if diagonal:
            _, roles, sets, get = self._scan("moments", ([], w, None, True, False, False, scale, True), nodes)
        else:
            # A row scale multiplies X. Only the weights enter the divisor.
            req = (g, scale, False) if w is None else (g, w, mean, scale)
            _, roles, sets, get = self._scan("colsums", req, nodes, conv)
        titems, wna, nrows, sw = [], None, None, None
        for i, (role, a, b) in enumerate(roles):
            if role == 1:
                nrows = get(i)
                self._remember_n(nrows[1].sum())
            elif role == 2:
                sw = get(i)
            elif role == 3:
                wna = get(i)
            elif role == 10:
                titems.append((a - 1, i))
        p = self.p
        if not grouped:
            items = []
            for t, i in titems:
                cells, m = get(i)
                items.append(self._item(cells, sets[i], m, t, grp=np.zeros(len(m), dtype=np.int32)))
            out = _core.remote_gsum(self._terms, items, p, len(self._vars), 1, _CELL_CAP)[0][0]
            if wna is not None and wna[1].sum() > 0:
                out[:] = np.nan
            if mean:
                with np.errstate(invalid="ignore", divide="ignore"):
                    out = out / (sw[1].sum() if sw is not None else self.n)
            return out
        g = nrows[0].keys["__xtx_g"]
        if g.isna().any():
            raise ValueError(_na_msg(name))
        with _labels(name):
            rows = pd.Series(nrows[1]).groupby(g.reset_index(drop=True), sort=False, observed=True).sum()
            ug = pd.Index(sorted(rows.index))
        G = len(ug)
        items = []
        for t, i in titems:
            cells, m = get(i)
            grp = np.ascontiguousarray(ug.get_indexer(cells.keys["__xtx_g"]).astype(np.int32))
            items.append(self._item(cells, sets[i], m, t, grp=grp))
        out = _core.remote_gsum(self._terms, items, p, len(self._vars), G, _CELL_CAP)[0]
        if wna is not None:  # (a missing weight makes the sums of its group missing)
            out[_group_sums(ug, wna[0].keys["__xtx_g"], wna[1]) > 0] = np.nan
        if mean:
            cells, m = sw if sw is not None else nrows
            den = _group_sums(ug, cells.keys["__xtx_g"], m)
            with np.errstate(invalid="ignore", divide="ignore"):
                out = out / den[:, None]
        return ug, out, rows

    def sum(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column sums (axis=0), weighted by `weights` (a column or SQL expression of the table), or row sums
        (axis=1, unweighted): a lazy :class:`~XtX._remote_columns.RemoteColumn`."""
        if _reduction_axis(axis, weights) == 1:  # (6099: a column)
            from ._remote_columns import row_sums

            return row_sums(self)
        return self._colsums(None, weights, False)

    def mean(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column means (axis=0), weighted by `weights` (sum(w x) / sum(w)), or row means (axis=1, unweighted):
        a lazy :class:`~XtX._remote_columns.RemoteColumn`."""
        if _reduction_axis(axis, weights) == 1:  # (6099: a column)
            from ._remote_columns import row_sums

            return row_sums(self, mean=True)
        return self._colsums(None, weights, True)

    def filter(self, predicate: Any) -> "RemoteDesign":
        """The rows where ``predicate`` holds: a new remote design, with the same columns.

        ``predicate`` is a Boolean :class:`~XtX._remote_columns.RemoteColumn` of this design: a comparison, or
        comparisons combined with ``&``, ``|`` and ``~`` (``D.filter((D.column("age") > 18) & (D @ b < 0))``).  A
        comparison with a missing value is False, so those rows are left out.  Rows are selected by a condition
        only: remote rows have no order, so there is no selection by position.

        The filtered design keeps the columns, levels and contrasts of this one (a level with no row left gives a
        column of zeros: the columns of a design do not depend on its rows).  Its row
        count ``n`` is deferred until needed.  It is another design: columns of
        this one do not combine with it (make them again on the filtered design), and it can be filtered or scaled
        again.  A predicate that no row satisfies gives a design of 0 rows, whose products are zeros.

        Examples
        --------
        >>> import duckdb, numpy as np, pandas as pd
        >>> import XtX
        >>> from formulaic import model_matrix
        >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, 2.0, 3.0, 5.0], "g": ["a", "b", "a", "b"]})
        >>> con = duckdb.connect()
        >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
        >>> D = model_matrix("~ g + x", con, materializer=XtX.FormulaicMaterializer,
        ...                 materializer_params={"table": "d"})
        >>> F = D.filter(D.column("x") > 1.5)
        >>> F.n, F.columns == D.columns
        (3, True)
        >>> bool(np.allclose(F.crossprod(), model_matrix("~ g + x", d, materializer=XtX.FormulaicMaterializer)[1:].crossprod()))
        True
        """
        from ._remote_columns import RemoteColumn, _nodes_used, _render_nodes

        if not (isinstance(predicate, RemoteColumn) and predicate._lgl):
            raise TypeError("`predicate` must be a Boolean remote column of the design (a comparison such as "
                            "`D.column(\"age\") > 18`); rows of a remote design are not selected by position.")
        if predicate._design is not self:
            raise ValueError("`predicate` is a column of another remote design.")
        if predicate.k != 1:
            raise ValueError(f"`predicate` must be one column, not {predicate.k}.")
        cond = predicate._sql[0]
        # (the nodes the predicate reads, products and computed columns, are part of the rows of the new design)
        nodes = _nodes_used(predicate._nodes, cond)
        src = _render_nodes(self._source, nodes)
        filt = _sql_fn("&", f"({self._filter})", _sql_fn("true", cond))
        # A filtered design has the original levels, even if some disappear.
        out = RemoteDesign(self._con, src, self._types, lambda: (*self._layout, None), filt, self._log,
                           self._pending_levels)
        out._held = (self._held, nodes)
        return out

    def __matmul__(self, B: Any):
        """``D @ b``: a lazy :class:`~XtX._remote_columns.RemoteColumn` (b a vector of p coefficients, or a p x K
        matrix for K columns)."""
        from ._remote_columns import design_mult

        return design_mult(self, B)

    def column(self, column: str):
        """A column of the remote data, or an expression of its columns, as a lazy column over the rows of the
        design (R's ``with(D, expr)``; for ``y - D @ b``).

        A column name gives that column as a double (numeric and boolean columns).  Any other string is
        translated as a formula term is (numeric columns, ``+ - * / **``, ``log``, ``exp``, ``sqrt``, ``abs``,
        ``np.<fn>``, ``I()`` and numbers); ``log`` is the natural log, as in Python and R.  A string that has no
        such translation is used as SQL text, where ``log()`` is DuckDB's base-10 logarithm: write ``ln()`` there.
        SQL text is cast to DOUBLE: a SQL comparison (``"x > 0"``) is 0 or 1 in arithmetic, NULL where an operand
        is NULL.

        Examples
        --------
        >>> import duckdb, pandas as pd, numpy as np
        >>> import XtX
        >>> from formulaic import model_matrix
        >>> con = duckdb.connect()
        >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, 2.0, 3.0, 5.0]})
        >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
        >>> D = model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer,
        ...                 materializer_params={"table": "d"})
        >>> z = D.column("log(y) + 2 * x")
        >>> bool(np.allclose(np.sort(np.asarray(z)), np.sort(np.log(d.y) + 2 * d.x)))
        True
        """
        from ._remote_columns import design_column

        return design_column(self, column)

    @property
    def _base(self) -> "RemoteDesign":
        return self

    def _weights(self, w: Any) -> Any:
        """`weights` as the scans of the design read them (RemoteScaled: as a column, for its product with the
        scale)."""
        return w

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        return f"<RemoteDesign {self.n} x {self.p}: {', '.join(self.columns[:6])}{', ...' if self.p > 6 else ''}>"

    def _statistic(self, stat: str, by: Any, w: Any, scale: Any = None):
        if by is None:
            return self._colsums(None, w, stat == "mean", scale)
        ug, S, _ = self._colsums(by, w, stat == "mean", scale)
        return GroupStatistics(S, self.columns, {"by": np.asarray(ug)})


_CHANGED = "the data changed after the design read them. Make the design again."


def _changed_msg(column: str, value: Any) -> str:
    return f"`{column}` has the value {value!r}, which is not one of its levels: {_CHANGED}"


def _remote_gram_args(D: Any, other: Any, by: Any) -> None:
    """The errors of the arguments of ``crossprod`` that only designs in memory take."""
    if by is not None:
        raise NotImplementedError("Gram matrices per group (`by=`) need a design in memory; for a remote design, "
                                  "compute each group's Gram matrix from its rows: "
                                  "`D.filter(D.column(\"g\") == 1).crossprod()`.")
    if other is None or unwrap(other) is D:
        return
    if not isinstance(other, _RemoteRows):
        raise TypeError("`other` must be a remote design; weights are given by keyword: `crossprod(weights=w)`.")
    raise NotImplementedError("The cross-Gram of two remote designs is not available: build one design whose "
                                  "formula has the columns of both, and take the block of its Gram matrix.")


# ----------------------------------------------------------------------------
# Building the design
# ----------------------------------------------------------------------------


def _factors(formula: Any) -> list:
    """The factors of a formula, in the order formulaic parses them: (expr, looked up by name) pairs."""
    out: dict[str, Any] = {}
    for t in formula:
        for fa in t.factors:
            if fa.eval_method.value != "literal":
                out.setdefault(fa.expr, fa)
    # (each with whether formulaic looks it up by name: a column, whatever its name)
    return [(fa.expr, fa.eval_method.value == "lookup") for fa in out.values()]


def _response(formula: Any, types: dict[str, str], duckdb: bool) -> list:
    """The columns of a response: numeric expressions."""
    out = []
    for t in formula:
        v = _classify(t.factors[0].expr, types, duckdb, t.factors[0].eval_method.value == "lookup")
        if len(t.factors) != 1 or v.kind != "numeric":
            raise NotImplementedError(f"The response of a remote design must be numeric: `{t}` is not. For a text column, "
                                      "make a numeric one in a view.")
        out.append(v)
    return out


def _categorical_call(tree: ast.AST | None) -> bool:
    """Only Formulaic's contrast registry and literal arguments may reach the prototype."""
    if not (isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and tree.func.id == "C"
            and 1 <= len(tree.args) <= 2 and isinstance(tree.args[0], ast.Name)):
        return False
    args = dict(zip(("contrasts",), tree.args[1:]))
    for kw in tree.keywords:
        if kw.arg not in ("contrasts", "levels", "spans_intercept") or kw.arg in args:
            return False
        args[kw.arg] = kw.value
    for key, value in args.items():
        if key == "contrasts":
            name = value.func if isinstance(value, ast.Call) else value
            if (isinstance(name, ast.Attribute) and isinstance(name.value, ast.Name) and name.value.id == "contr"
                    and name.attr in {"sum", "helmert", "poly", "SAS", "diff", "treatment", "custom"}):
                if not isinstance(value, ast.Call):
                    continue
                if any(kw.arg is None for kw in value.keywords):
                    return False
                value = ast.Tuple(elts=[*value.args, *(kw.value for kw in value.keywords)])
        try:
            ast.literal_eval(value)
        except (ValueError, TypeError):
            return False
    return True


def _classify(expr: str, types: dict[str, str], duckdb: bool, lookup: bool = False) -> _Var:
    """What a factor of the formula is: a categorical variable (a bare column that is text or an ENUM,
    or C(column) with optional contrasts and levels), or a numeric expression.
    `lookup`: formulaic uses a bare or backticked name such as `my col`."""
    e = expr if lookup else expr.strip()
    if lookup and not e.isidentifier() and e not in types:
        raise _NoColumn(e)
    if (lookup or e.isidentifier()) and e in types:
        k = _colkind(types[e])
        if k == "text":
            return _Var("factor", expr, col=e, coltype=2)
        if k in ("int", "float", "bool"):  # (formulaic reads a boolean column as 0/1)
            return _Var("numeric", expr, sql=_Translator(types, duckdb).numeric_column(e), inputs=[e])
        raise NotImplementedError(f"column `{e}` has type {types[e]}, which remote designs do not support.")
    ue, aliases = _unquote(e, types)
    try:
        tree = ast.parse(ue, mode="eval").body
    except SyntaxError:
        tree = None
    if _categorical_call(tree):
        col = aliases.get(tree.args[0].id, tree.args[0].id)
        if col not in types:
            raise _NoColumn(col)
        k = _colkind(types[col])
        if k not in ("text", "bool", "int"):
            raise NotImplementedError(f"C({col}): column `{col}` has type {types[col]}; remote designs make "
                                      "factors of text, boolean and integer columns.")
        return _Var("factor", expr, col=col, coltype=2 if k == "text" else 0,
                    fixed_levels=any(kw.arg == "levels" for kw in tree.keywords))
    tr = _Translator(types, duckdb)
    sql = tr(e)
    return _Var("numeric", expr, sql=sql, inputs=tr.columns)


def _var_ok(v: _Var) -> str:
    """The condition that variable v is present in a row."""
    return _core.sql_text("var_ok", 1 if v.kind == "factor" else 3, v.col, v.sql, None)


def _filter(vars_: list[_Var]) -> str:
    return _core.sql_text("filter_ok", [_var_ok(v) for v in vars_])


def remote_design(spec: Any, con: Any, table: str | None = None, *, response: Any = None,
                  include: Any = None, _select: str | None = None, _lhs: bool = False) -> tuple[RemoteDesign, Any]:
    """The design of a formulaic ``ModelSpec`` on the rows of a table, and the column of the formula `response` (or
    None).  ``_select``: the statement of rows that are not a table (Parquet paths).  ``_lhs``: describe the response
    as a variable of the design, as R does (the tests compare the statements)."""
    if table is None and _select is None:
        raise ValueError("A connection needs the name of a table or view: give `materializer_params={\"table\": name}`, "
                         "or `con.table(name)` with DuckDB.")
    _no_nul(table, "table")
    log: Any = [] if _LOG_SQL else deque(maxlen=0)

    def run(q: str):
        log.append(q)
        with in_turn(con):
            rows = con.execute(q).fetchall()
        return rows

    duckdb = dialect_of(con) == "duckdb"
    from ._remote_source import RelationConnection, find_table, source_of_views

    if not duckdb:
        select, types = con.source(table)
    else:
        # Each statement looks a name up again, and a new temporary table would take its place: so the statements have
        # the complete name. (One that the catalog does not have stays as it is: DuckDB can read a file by it.) A stored
        # table is never drawn again.
        name, stored = [table] if table is not None else con.table() if isinstance(con, RelationConnection) else [], False
        found = find_table(run, name)
        if len(found) == 1:
            *name, stored = found[0]
        select = _sql_fn("table", ".".join(_quote(name))) if table is not None or found else _select
        if not stored and (table is not None or isinstance(con, RelationConnection)):
            select = source_of_views(con, select, table, select if table is not None or found else con.sql())
        if isinstance(con, RelationConnection):
            with in_turn(con):
                types = con.types()
        else:
            types = {r[0]: r[1] for r in run(_sql_fn("describe", select))}

    variables = [_classify(e, types, duckdb, lk) for e, lk in _factors(spec.formula)]
    ys = [] if response is None else _response(response, types, duckdb)
    extra = _included(include, types, duckdb)
    filt = _filter((ys[:1] if _lhs else []) + variables + ys + extra)

    def load():
        return _layout(spec, variables, ys, _lhs, types, duckdb, select, filt, run)

    D = RemoteDesign(con, select, types, load, filt, log, any(v.kind == "factor" for v in variables))
    if response is None:
        return D, None
    from ._remote_columns import RemoteColumn

    return D, RemoteColumn(D, [v.sql for v in ys], (), vec=False, label=[v.expr for v in ys])


def _included(include, types, duckdb):
    """Extra variables in the complete-case filter, independent of the design's terms."""
    if include is None:
        return []
    if isinstance(include, str):
        from formulaic import Formula

        formula = Formula(include)
        if hasattr(formula, "lhs"):
            raise ValueError("`include` must be one-sided.")
        return [_classify(e, types, duckdb, lookup) for e, lookup in _factors(formula)]
    if not isinstance(include, (list, tuple)) or not all(isinstance(x, str) for x in include):
        raise TypeError("`include` must be a one-sided formula string or a list of column names.")
    return [_classify(name, types, duckdb, True) for name in include]


def _level_keys(expr, levels, observed, column_type):
    """Check the database keys before using them in equality tests or a join.

    In particular an integer column compares 1 and '01' as equal. An invalid
    numeric literal would instead generate NULL and poison a sum contrast.
    """
    kind = _colkind(column_type)
    keys = []
    for x in levels:
        if kind == "int":
            if isinstance(x, (bool, np.bool_)) or not (
                isinstance(x, (int, np.integer))
                or (isinstance(x, (float, np.floating)) and x.is_integer())
            ):
                raise ValueError(f"Factor `{expr}` requires whole-number levels for an integer column.")
            key = str(int(x))
        elif kind == "bool":
            if not isinstance(x, (bool, np.bool_)):
                raise ValueError(f"Factor `{expr}` requires Boolean levels for a Boolean column.")
            key = str(x).lower()
        else:
            if not isinstance(x, str):
                raise ValueError(f"Factor `{expr}` requires string levels for a text column.")
            key = x
        keys.append(observed.get(x, key))
    if len(set(keys)) != len(keys):
        raise ValueError(f"Factor `{expr}` has distinct levels with the same database key.")
    return keys


def _layout(spec, variables, ys, _lhs, types, duckdb, select, filt, run):
    # the prototype: the columns of the categorical variables, every level of each (formulaic orders them);
    # the numeric variables are not evaluated (their SQL is): F.design() gives them columns of ones
    n = None
    proto: dict[str, Any] = {}
    texts: dict[str, tuple[list, list]] = {}
    # ENUM order is the declared domain. With fixed levels only retained
    # values can be new, so do not fabricate observations of unused labels.
    fixed = {v.col for v in variables if v.expr in spec.encoder_state or v.fixed_levels}
    for v in variables:
        if v.kind != "factor" or v.col in proto:
            continue
        q = _sql_column(v.col)
        cats = None
        if types[v.col].startswith("ENUM"):
            rng = run(_sql_fn("enum", q, select))
            cats = [str(x) for x in rng[0][0]] if rng else []
            if v.col not in fixed:
                proto[v.col] = pd.Categorical(cats, categories=cats)
                texts[v.col] = (cats, cats)
                continue
        key = f'{q} COLLATE "binary"' if _binary_key(duckdb, types[v.col]) else q
        rows = run(_core.sql_text("reduce", "sum", f"({select})", filt, [key, key], [], None, "duckdb", False, False,
                                  [False, True]))
        if n is None:  # (the first scan of levels gives the number of complete rows too)
            n = sum(int(r[2]) for r in rows)
        if not rows:
            raise ValueError("The remote data has no rows with every variable of the formula present.")
        observed = [r[0] for r in rows]
        proto[v.col] = pd.Series(observed) if cats is None else pd.Categorical(observed, categories=cats)
        texts[v.col] = (observed, [r[1] for r in rows])
    n_rows = max([len(x) for x in proto.values()] + [1])
    frame = {}
    for c, x in proto.items():
        if isinstance(x, pd.Series) and len(x) < n_rows:
            x = pd.Series(list(itertools.islice(itertools.cycle(x.tolist()), n_rows)))
        elif isinstance(x, pd.Categorical) and len(x) < n_rows:
            x = pd.Categorical(list(itertools.islice(itertools.cycle(list(x)), n_rows)), categories=x.categories)
        frame[c] = x
    data = pd.DataFrame(frame, index=range(n_rows))
    numeric = {v.expr for v in variables if v.kind == "numeric"}
    S = F.design(spec, data, numeric=numeric)._structure
    if S is None:
        raise NotImplementedError("this formula has a term that remote designs do not support.")
    if S.n != n_rows:  # a dropped prototype row could take a level with it
        raise RuntimeError("the prototype of the remote design lost rows; please report this formula.")

    # variables in the order of the structure (the order of the statements), with their levels
    by_expr = {v.expr: v for v in variables}
    order: list[_Var] = ys[:1] if _lhs else []
    ids: dict[int, int] = {}
    seen: dict[int, str] = {}
    for t in S.terms:
        for c in t.components:
            seen.setdefault(c.var, c.expr)
            if c.kind == "n" and c.values.shape[1] != 1:
                raise NotImplementedError(f"`{c.expr}` has several columns, which remote designs do not support.")
    for var in sorted(seen):
        v = by_expr.get(seen[var])
        if v is None:
            raise NotImplementedError(f"`{seen[var]}` is not a variable remote designs know.")
        order.append(v)
    # levels: formulaic's, and the key the database prints for each
    for t in S.terms:
        for c in t.components:
            v = by_expr[c.expr]
            if c.kind == "f":
                vals, txt = texts[v.col]
                tx = dict(zip(vals, txt))
                v.levels = list(c.levels)
                v.texts = _level_keys(v.expr, c.levels, tx, types[v.col]) if v.col in fixed else [tx[x] for x in c.levels]
    ids = {}
    for pos, v in enumerate(order):
        for var, ex in seen.items():
            if ex == v.expr:
                ids[var] = pos + 1
    return S, order, ids, n
