"""The term structure of a formulaic model matrix, without the matrix.

formulaic builds a model matrix in three steps: it evaluates each factor of
the formula (numeric transforms, categorical variables), decides the scope of
each term (which categorical factors lose a level so that the matrix is
structurally full rank), and multiplies the encoded factors of each term
column by column. The first two steps are cheap and are what XtX needs; the
third forms the dense matrix, which XtX avoids. This module runs formulaic's
own code for the first two steps (its materializer) and describes each
scoped term to the C core instead of multiplying:

* a numeric factor gives its encoded columns (an n x k matrix);
* a categorical factor gives integer codes and a small table: the encoded
  row of each level, given by formulaic's contrast object, so that the
  entries are those formulaic would put in the
  matrix (treatment, sum, Helmert, polynomial or custom contrasts alike).
  Treatment and SAS contrasts (and full dummies) give an index map
  instead, the column of each level's single 1, so that a factor of L
  levels takes O(L) memory rather than an L x (L - 1) table.

The core fills the dense matrix by multiplying a term's factors in
formulaic's order. For terms this module cannot describe, such as a
scaled term or a factor with its own encoder, formulaic builds the dense
matrix. Both paths widen numeric factors to float64 before multiplication.

All this is a materializer, formulaic's way to add an output: a subclass of
its own class for the data (pandas or narwhals), whose last step builds a
design. That step, _build_model_matrix(), is not one of the methods that
formulaic asks a materializer to define, which is why the dependency is
pinned to formulaic 1.x; the tests compare every design with formulaic's own
matrix. The class claims no type of data (SUPPORTS_INPUT), so formulaic only
uses it when asked, and is unchanged for its other users.

Rows in DuckDB are the exception: SQL evaluates the formula, so the class
for them replaces the whole of get_model_matrix(), and formulaic only sees
the levels of the factors (_remote.py).
"""

from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Iterator, Mapping
from typing import Any
from uuid import uuid4

import formulaic
import numpy as np
import pandas as pd

from ._optional import check_formulaic

check_formulaic(formulaic.__version__)  # (before the imports of its parts, which another version may not have)

from formulaic import ModelMatrices, ModelMatrix, ModelSpec, ModelSpecs
from formulaic.errors import FactorEncodingError, FormulaMaterializationError
from formulaic.materializers import FormulaMaterializer, NAAction
from formulaic.materializers.pandas import PandasMaterializer
from formulaic.materializers.types import EvaluatedFactor, FactorValues
from formulaic.materializers.base import EncodedTermStructure
from formulaic.parser.types import Factor
from formulaic.transforms.contrasts import ContrastsState, SASContrasts, TreatmentContrasts
from formulaic.utils.layered_mapping import LayeredMapping
from interface_meta import override

from ._design import Design
from ._numpy import floats
from ._pandas import to_pandas
from ._remote import is_connection, remote_design
from ._remote_dialects import is_database
from ._remote_source import (column_names, database_design, is_parquet_source, is_relation, parquet_design,
                             relation_design)
from ._structure import Builder, Structure, _immutable
from ._structure import Term as Term  # resolve terms in designs pickled before the move

# Treatment and SAS contrasts as index maps (False: dense tables, for tests)
IMPLICIT = True


def _columns(values: Any) -> np.ndarray:
    """A column (or a dict of columns) as a float64 vector."""
    if hasattr(values, "toarray"):  # sparse
        values = values.toarray()
    if isinstance(values, FactorValues):
        values = values.__wrapped__
    return floats(values, "A variable of the formula").reshape(-1)


def _dtype(values: Any) -> np.dtype:
    """The dtype of an encoded column, as formulaic keeps it."""
    if isinstance(values, FactorValues):
        values = values.__wrapped__
    dt = getattr(values, "dtype", None)
    if dt is None:
        return np.asarray(values).dtype
    try:
        return np.dtype(dt)
    except TypeError:
        pass
    if getattr(dt, "numpy_dtype", None) is not None:  # a pandas extension dtype
        return np.dtype(dt.numpy_dtype)
    try:  # polars and other series: the numpy type of an empty slice
        return np.dtype(values[:0].to_numpy().dtype)
    except Exception:
        return np.dtype(np.float64)


def _take(values: Any, kept: np.ndarray | None) -> Any:
    """The rows `kept` of a column (None: all), by position. (formulaic drops the others by their labels, which is
    slow, and fails when the index repeats a label.)"""
    if kept is None:
        return values
    if isinstance(values, pd.Series):
        return values.iloc[kept]
    if isinstance(values, pd.Index):
        return values.take(kept)
    if hasattr(values, "tocsr"):
        return values.tocsr()[kept]
    return values[kept] if hasattr(values, "to_numpy") else np.asarray(values)[kept]


def _raw(values: Any) -> Any:
    if isinstance(values, FactorValues):
        values = values.__wrapped__
    if hasattr(values, "to_pandas") and not isinstance(values, (pd.Series, pd.DataFrame)):
        values = to_pandas(values)  # polars, pyarrow
    return values


def _codes(expr: str, codes: np.ndarray, values: Any, levels: Any) -> np.ndarray:
    """The code of each row among the levels (from 1), from its code among the distinct `values` (from 0; -1: missing).
    As in R, a value that is not a level is an error, unless no row has it (a category of the dtype). So is a missing
    value (na_action="ignore"): formulaic's row of zeros is that of the reference level."""
    if (codes < 0).any():
        raise FactorEncodingError(f"factor `{expr}` has missing values: drop their rows (na_action=\"drop\"), or make "
                                  "them a level, for instance with `fillna(\"missing\")`.")
    out = (pd.Index(levels).get_indexer(values).astype(np.int32) + 1)[codes]
    if not out.all():
        new = [values[k] for k in np.unique(codes[out == 0])]
        shown = ", ".join(repr(v) if isinstance(v, str) else str(v) for v in new[:5])
        shown += f", ... ({len(new)} in all)" if len(new) > 5 else ""
        raise FactorEncodingError(f"factor `{expr}` has new level{'s' if len(new) > 1 else ''} {shown}")
    return out


def _coded(spec: ModelSpec, ev: EvaluatedFactor, reduced: bool, kept: np.ndarray | None, partition=None):
    """The codes and the levels of a categorical factor, formulaic's encoding of no rows and its contrasts; None for
    an encoder other than formulaic's contrasts."""
    encoder = ev.metadata.encoder
    if encoder is not None and (getattr(encoder, "__module__", None) or "").split(".")[0] != "formulaic":
        return None

    def distinct(raw: Any) -> tuple:
        data = pd.Series(_take(raw, kept))
        if isinstance(data.dtype, pd.CategoricalDtype):
            return data.cat.codes.to_numpy(), data.dtype.categories
        return pd.factorize(data)

    raw, state = _raw(ev.values), spec.encoder_state.get(ev.expr, (None, {}))[1]
    if isinstance(raw, dict):  # (formulaic encodes these columns, each with levels of its own)
        for key, column in raw.items():
            if "categories" in state.get(key, {}):
                _codes(f"{ev.expr}[{key}]", *distinct(column), state[key]["categories"])
        return None
    if partition is None:
        codes, values = distinct(raw)
    # formulaic's encoder on no rows of a categorical, in a fresh materializer (nothing is taken from the caches of
    # the real one): it finds the levels, records its state and names the columns
    if partition is not None:
        levels = partition.levels
    elif "categories" in state:
        levels = state["categories"]
    else:
        levels = values if isinstance(getattr(raw, "dtype", None), pd.CategoricalDtype) else pd.Series(
            values).astype("category").cat.categories
    empty = FactorValues(pd.Series(pd.Categorical([], categories=levels)), metadata=ev.metadata)
    # ("numpy": a data frame would be split in one pandas Series per level, 12 microseconds each)
    encoded = PandasMaterializer(pd.DataFrame(index=range(0)))._encode_evaled_factor(
        EvaluatedFactor(factor=ev.factor, values=empty, variables=ev.variables), spec.update(output="numpy"), [],
        reduced_rank=reduced)
    state = spec.encoder_state[ev.expr][1]
    if not isinstance(state.get("contrasts"), ContrastsState):
        del spec.encoder_state[ev.expr]  # (formulaic encodes the whole column instead)
        return None
    levels = list(state["categories"])
    if partition is None:
        ids = _codes(ev.expr, codes, values, levels)
    elif levels == partition.levels:
        ids = partition.codes
    else:
        raise FactorEncodingError(f"Factor `{ev.expr}` has inconsistent level orders.")
    return ids, levels, encoded, state["contrasts"].contrasts


def _categorical(spec: ModelSpec, ev: EvaluatedFactor, reduced: bool, kept: np.ndarray | None, partition=None):
    """Codes, levels, contrast table (None with an index map), names, dtypes and index map of a categorical
    factor; None for an encoder other than formulaic's contrasts."""
    coded = _coded(spec, ev, reduced, kept, partition)
    if coded is None:
        return None
    codes, levels, encoded, contrasts = coded
    names, dtypes = list(encoded), [_dtype(v) for v in encoded.values()]
    if IMPLICIT and type(contrasts) in (TreatmentContrasts, SASContrasts):
        # each level has its own column, but for the reference level
        coding = contrasts.get_coding_column_names(levels, reduced_rank=reduced) if names else []
        column = {v: j for j, v in enumerate(coding)}
        return codes, levels, None, names, dtypes, np.array([column.get(v, -1) for v in levels], dtype=np.int32)
    table = np.zeros((len(levels), len(names)), dtype=np.float64, order="F")
    if names:
        # (+ 0.0: a zero is never negative, as in formulaic's product of the dummies and this matrix)
        table[:] = contrasts.get_coding_matrix(levels, reduced_rank=reduced).to_numpy() + 0.0
    return codes, levels, table, names, dtypes, None


def _widen(v: Any) -> Any:
    """Numeric values as float64: a column, a matrix, a data frame or a dict of columns (several columns of one
    factor); anything else unchanged."""
    if isinstance(v, FactorValues):
        return FactorValues(_widen(v.__wrapped__), metadata=v.__formulaic_metadata__)
    if isinstance(v, dict):
        return type(v)((k, _widen(x)) for k, x in v.items())
    if isinstance(v, pd.DataFrame):
        return v.astype({c: np.float64 for c in v.columns if _widens(_dtype(v[c]))})
    if isinstance(v, (pd.Series, np.ndarray)):
        return v.astype(np.float64) if _widens(_dtype(v)) else v
    if hasattr(v, "cast") and hasattr(v, "dtype"):  # a narwhals series
        if _widens(_dtype(v)):
            import narwhals.stable.v1 as nw

            return v.cast(nw.Float64)
    return v


def _widens(dt: np.dtype) -> bool:
    return dt != np.float64 and dt.kind in "biuf"


def _dtypes(m: Any) -> list[np.dtype]:
    """The numpy dtypes of the columns of a data frame (pandas, or another type narwhals knows)."""
    return [_dtype(m[c]) for c in m.columns]


class _Terms(list):
    """Formulaic preserves its term list across ModelSpec.update and prediction."""

    def __init__(self, terms, schema):
        super().__init__(terms)
        self.schema = schema


def _structure(mat: FormulaicMaterializer, spec: ModelSpec, drop_rows: list[int]) -> Structure | None:
    """The structure of formulaic's model matrix, from its materializer (which has evaluated the factors), the spec
    and the rows to drop, or None when it has a term this module does not describe."""
    if spec.structure:
        scoped = [(s.term, [st.rehydrate(mat.factor_cache) for st in s.scoped_terms]) for s in spec.structure]
    else:
        terms = mat._cluster_terms(spec.formula, cluster_by=spec.cluster_by)
        scoped = list(mat._get_scoped_terms(terms, ensure_full_rank=spec.ensure_full_rank))

    n = mat.nrows - len(drop_rows)
    builder = Builder(n)
    structure = []
    for term, scoped_terms in scoped:
        term_names: list[str] = []
        for st in scoped_terms:
            if st.scale != 1:
                return None
            if len(st.factors) > 31:  # (SMAXC - 1 of the C core)
                return None
            if not st.factors:
                builder.add(["Intercept"], [])
                term_names.append("Intercept")
                continue
            comps = []
            for sf in st.factors:
                ev = sf.factor
                kind = ev.metadata.kind
                if kind is Factor.Kind.CATEGORICAL:
                    component = builder.get(ev.expr, sf.reduced)
                    if component is None:
                        # Both contrasts encode the same evaluated variable on these rows.
                        partition = builder.get(ev.expr, not sf.reduced)
                        encoding = _categorical(spec, ev, sf.reduced, mat.kept(drop_rows), partition)
                        if encoding is None:
                            return None
                        codes, levels, table, names, dtypes, cmap = encoding
                        component = builder.factor(ev.expr, codes, names, variant=sf.reduced, expr=ev.expr,
                                                   contrast=table, levels=levels, dtypes=dtypes, cmap=cmap)
                elif kind is Factor.Kind.NUMERICAL:
                    encoded = mat._encode_evaled_factor(ev, spec, drop_rows, reduced_rank=sf.reduced)
                    if not encoded:
                        return None
                    names = list(encoded)
                    component = builder.get(ev.expr, tuple(names))
                    if component is None:
                        columns = [_columns(v) for v in encoded.values()]
                        if any(len(col) != n for col in columns):
                            return None
                        component = builder.numeric(ev.expr, columns, variant=tuple(names), names=names,
                                                    expr=ev.expr, dtypes=[_dtype(v) for v in encoded.values()],
                                                    owned=True)
                else:
                    return None
                comps.append(component)
            # formulaic's column names: the product of the factors' columns,
            # the first factor varying fastest
            names = [
                ":".join(p[::-1])
                for p in itertools.product(*reversed([c.names for c in comps]))
            ]
            if not names:
                continue
            builder.add(names, comps)
            term_names += names
        structure.append((term, scoped_terms, term_names))

    if spec.structure:
        for s, (_, _, names) in zip(spec.structure, structure):
            if list(s.columns) != names:
                return None
    else:
        spec = spec.update(
            structure=[
                EncodedTermStructure(term, [st.copy(without_values=True) for st in sts], names)
                for term, sts, names in structure
            ]
        )

    schema = getattr(spec.structure, "schema", None)
    result = builder.finish(index=mat.kept_index(drop_rows), backend=mat.backend(), data=mat.source,
                            kept=mat.kept(drop_rows), context=mat.kept_context(), schema=schema)
    if result.schema is not schema:
        spec = spec.update(structure=_Terms(spec.structure, result.schema))
    result.spec = mat._own(spec)
    return result


class FormulaicMaterializer(FormulaMaterializer):
    """Build XtX designs from formulas with formulaic.

    Pass ``materializer=XtX.FormulaicMaterializer`` to ``model_matrix()`` or formulaic's other functions.

    The kind of design depends on the data.

    With a data frame of pandas, polars or pyarrow, or anything else that formulaic accepts, formulaic evaluates the
    formula, and the result is a :class:`Design`.

    With a ``LazyFrame`` of polars or a data frame of dask, the columns of the formula are loaded in memory, and the
    result is a :class:`Design`. ``materializer_params={"columns": ["w"]}`` loads others, for :meth:`Design.column`.
    The other lazy frames that narwhals knows (PySpark, Ibis, SQLFrame, ...) can be larger than memory: they are
    loaded in the same way with ``materializer_params={"collect": True}``, and are an error without it.

    With a DuckDB relation, such as ``con.table("d")`` or ``con.sql("SELECT ...")``, with a DuckDB connection and the
    name of a table or view in ``materializer_params={"table": name}``, or with paths of Parquet files (a string, globs
    allowed, or a list of them), the rows stay in the database, which evaluates the formula, and the result is a
    :class:`RemoteDesign`. The path of a file that exists is that file, also when its name has ``[``, ``*`` or ``?``.
    With ``materializer_params={"include": ["w", "firm"]}``, rows missing either extra column are
    dropped without adding regressors. A one-sided formula string, such as ``"~ w + firm"``, works too.
    A numeric design can have zero complete rows. Factor levels are read on the first request
    for a product, column layout or model spec. A categorical column can use
    Formulaic's built-in contrasts, for example ``C(f, contr.sum)`` or
    ``C(f, contr.treatment("B"), levels=["A", "B", "C"])``. Remote contrast
    arguments and levels must be literals. Formulaic constructs the contrast
    from the level labels while the rows stay in the database.
    Each product reads the rows again, so that they must stay the same. A DuckDB relation or view that draws a sample
    or calls a random function is an error: store its rows in a table first. A product whose scan counts another number
    of rows than an earlier one is an error too, and so is a new level of a factor. Other changes are not seen: rows
    modified in place, or a random view of another database.

    A connection to another database works in the same way, with the name of a table or view in
    ``materializer_params={"table": name}``, or ``"schema.name"``: PostgreSQL, MySQL, MariaDB, SQLite, Spark, Trino,
    Athena or BigQuery, as a DB-API connection, an engine or connection of SQLAlchemy, or a session of PySpark. The SQL
    for BigQuery is only checked for its syntax. SQL Server is not supported. An engine lends a connection for each
    statement, so that a design can live long and serve several threads at a time. XtX does not close a connection that
    you made.

    The result is formulaic's ``ModelMatrix`` around the design, or one for each part of the formula (``m.lhs``,
    ``m.rhs``). Its ``model_spec`` makes the same design of new data in a data frame, with the levels, contrasts and
    transform state of the first data: ``m.model_spec.get_model_matrix(new)``.

    In memory, XtX preserves formulaic's retained rows and the names, order and meaning of its columns.
    Dense finite values match exactly, including signed zeros. Infinities have the same sign and NaNs occur
    in the same positions. NaN payloads may differ.

    Numeric interactions are an exception. XtX converts numeric variables to float64 before multiplying
    them in ``a:b``. Formulaic uses the variables' own dtypes, so ``int8`` 100 times 100 gives 16 in formulaic
    and 10000 in XtX.

    XtX raises ``FactorEncodingError`` for an observed level outside the original or explicitly supplied
    levels (``C(v, levels=...)``). Formulaic warns and encodes that row with zeros. Unused categories are
    harmless. With ``na_action="ignore"``, missing factor values also raise an error and missing numeric
    values become NaNs. Reusing a model specification requires the same factor kinds on new data.

    Formulas are Python code, which formulaic evaluates for data in memory: pass them only from sources you trust.

    Examples
    --------
    >>> import duckdb, numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, 2.0, 3.0, 5.0], "f": list("abab")})
    >>> m = model_matrix("y ~ x + f", d, materializer=XtX.FormulaicMaterializer)
    >>> m.rhs.columns
    ['Intercept', 'x', 'f[T.b]']
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> r = model_matrix("y ~ x + f", con.table("d"), materializer=XtX.FormulaicMaterializer)
    >>> np.allclose(r.rhs.T @ r.lhs, m.rhs.T @ m.lhs)
    True
    """

    REGISTER_NAME = "XtX"  # (a ModelSpec keeps the name of its materializer, not the class)
    REGISTER_OUTPUTS = ("XtX",)

    NATIVE: type[FormulaMaterializer]  # formulaic's own class for the data

    def __new__(cls, data: Any, *args: Any, **kwargs: Any) -> FormulaicMaterializer:
        if cls is FormulaicMaterializer:
            data = _native(data)
            if is_connection(data) or is_parquet_source(data) or is_relation(data) or is_database(data):
                cls = _RemoteMaterializer
            elif _is_lazy(data):
                cls = _LazyMaterializer
            else:
                cls = _materializer_class(FormulaMaterializer.for_data(data))
        return object.__new__(cls)

    @override
    def _init(self) -> None:
        if self.params:
            raise ValueError("`materializer_params` are for lazy frames, and for data in DuckDB or Parquet files.")
        self.data = self.source = _native(self.data)  # (formulaic converts some data)
        if isinstance(self.source, pd.DataFrame):  # (a view: `d["x"] = ...` or a sort later must not change D.column())
            self.source = self.source.copy(deep=False)
        super()._init()

    def backend(self) -> Any:
        # The implementation narwhals finds for the data (polars, pyarrow, ...), which formulaic's "narwhals"
        # output returns; None for pandas, which formulaic encodes itself.
        if isinstance(self.data, pd.DataFrame):
            return None
        import narwhals as nw

        return nw.from_native(self.source, eager_only=True).implementation

    @override
    def get_model_matrix(self, spec: Any, drop_rows: Any = None, **spec_overrides: Any) -> Any:
        self._row_origin = uuid4().bytes
        try:
            return super().get_model_matrix(spec, drop_rows, **spec_overrides)
        finally:  # (formulaic keeps the materializer in a reference cycle: its columns would wait for the collector)
            self.factor_cache, self.encoded_cache, self._kept = {}, {}, ((), None)

    _kept: tuple = ((), None)

    def kept(self, drop_rows: list[int]) -> np.ndarray | None:
        """The positions of the rows that are not in `drop_rows`, or None for all the rows (found once for the parts
        of a formula and their factors)."""
        if self._kept[0] is not drop_rows:
            keep = None
            if len(drop_rows):
                mask = np.ones(self.nrows, dtype=bool)
                mask[np.asarray(drop_rows, dtype=np.intp)] = False
                keep = _immutable(np.flatnonzero(mask))
            self._kept = (drop_rows, keep)
        return self._kept[1]

    def kept_index(self, drop_rows: list[int]) -> Any:
        return _take(self.source.index, self.kept(drop_rows)) if isinstance(self.source, pd.DataFrame) else None

    @override
    def _encode_numerical(self, values: Any, metadata: Any, encoder_state: Any, spec: ModelSpec,
                          drop_rows: Any) -> Any:
        return super()._encode_numerical(_take(values, self.kept(drop_rows)), metadata, encoder_state, spec, [])

    def kept_context(self) -> dict | None:
        # The context that the design keeps, for D.column(): the dictionary given to formulaic, or, of all
        # the variables where model_matrix() was called, those of the formula.
        if isinstance(self.context, dict):
            return self.context or None
        used = {v.split(".")[0] for e in self.factor_cache.values() for v in e.variables or () if v.source == "context"}
        return {k: self.context[k] for k in used} or None

    @override
    def _build_model_matrix(self, spec: ModelSpec, drop_rows: Any) -> ModelMatrix:
        # A categorical that is now a number would fill each of its indicators. (formulaic has this check, but gives it
        # a spec without the encoder state.)
        for factor in {f for term in spec.formula for f in term.factors if f.expr in spec.encoder_state}:
            was, now = spec.encoder_state[factor.expr][0], self.factor_cache[factor.expr].metadata.kind
            if was is not now:
                raise FactorEncodingError(f"`{factor.expr}` was {was.value} in the data of the model specification, "
                                          f"but it is {now.value} in these data. Convert it to the same type.")
        native = spec.update(materializer=self.NATIVE.REGISTER_NAME, output=self.NATIVE.REGISTER_OUTPUTS[0])
        S = _structure(self, native, drop_rows)
        D = self._dense(native, drop_rows) if S is None else Design(structure=S)
        D._row_origin = self._row_origin
        return DesignMatrix(D, spec=D.model_spec)

    def _own(self, spec: ModelSpec) -> ModelSpec:
        # The spec of a design: it makes designs, of data in a data frame.
        return spec.update(materializer=self.REGISTER_NAME, materializer_params={}, output="XtX")

    def _dense(self, spec: ModelSpec, drop_rows: Any) -> Design:
        # The design of formulaic's matrix, for a formula that is not described by a structure. Its numeric factors
        # are converted to float64 before formulaic multiplies them: XtX's products are in float64 (int8 a:2 is 200,
        # not -56). Categorical factors (C(a) of an integer a) keep their values and level names.
        self.encoded_cache = {}
        for factor in {f for term in spec.formula for f in term.factors}:
            if self.factor_cache[factor.expr].metadata.kind is Factor.Kind.CATEGORICAL:
                _coded(spec, self.factor_cache[factor.expr], False, self.kept(drop_rows))  # (a new level or a missing value is an error)
        for expr, e in list(self.factor_cache.items()):
            if e.metadata.kind is Factor.Kind.NUMERICAL:
                self.factor_cache[expr] = EvaluatedFactor(factor=e.factor, values=_widen(e.values),
                                                          variables=e.variables)
        mm = super()._build_model_matrix(spec, drop_rows)
        D = Design._owned_dense(np.asarray(mm.to_numpy(), dtype=np.float64), names=list(mm.columns),
                                spec=self._own(mm.model_spec), index=self.kept_index(drop_rows),
                                dtypes=_dtypes(mm.__wrapped__), backend=self.backend())
        D._row_selection = self.kept(drop_rows)
        D._src = (self.source, D._row_selection, self.kept_context())
        D._row_source = True
        return D


@functools.cache
def _materializer_class(native: type[FormulaMaterializer]) -> type[FormulaicMaterializer]:
    return type(f"XtX{native.__name__}", (FormulaicMaterializer, native), {"NATIVE": native})


def _native(data: Any) -> Any:
    """The frame inside a frame of narwhals, or the data."""
    if type(data).__module__.partition(".")[0] != "narwhals":
        return data
    import narwhals as nw

    return nw.to_native(data, pass_through=True)


def _is_lazy(data: Any) -> bool:
    """Is `data` a frame whose rows narwhals has to load? (DuckDB relations have a materializer of their own.)"""
    import narwhals as nw

    return isinstance(nw.from_native(data, pass_through=True), nw.LazyFrame)


def used_columns(spec: ModelSpec | ModelSpecs, names: list[str], others: Any = ()) -> list[str]:
    """The columns `names` of the data that a spec can read, and `others`: every one whose name is in the text of a
    factor (formulaic's `required_variables` misses some, such as x in poly(x, 2)). The first one if there is none,
    for the number of rows."""
    exprs: list[str] = []
    ModelSpecs(spec)._map(lambda s: exprs.extend(f.expr for t in s.formula for f in t.factors))
    text = "\n".join(exprs)
    return [c for c in names if c in others or re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text)] or names[:1]


class _LazyMaterializer(FormulaicMaterializer, PandasMaterializer):
    """The materializer of lazy frames: it loads the columns of the formula, and gives them to the materializer of
    the data frame that they make."""

    @override
    def _init(self) -> None:
        import narwhals as nw

        unknown = set(self.params) - {"columns", "collect"}
        if unknown:
            raise ValueError(f"The `materializer_params` of a lazy frame are 'columns' and 'collect', not {unknown}.")
        self.frame = nw.from_native(_native(self.data))
        self.names = self.frame.collect_schema().names()
        if not (self.frame.implementation.is_polars() or self.frame.implementation.is_dask()
                or self.params.get("collect") is True):
            raise ValueError(f"The rows of this {type(self.frame.to_native()).__name__} are not in memory. To load the "
                             'columns of the formula, use `materializer_params={"collect": True}`.')
        columns = self.params.get("columns", ())
        self.columns = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in self.columns if c not in self.names]
        if missing:
            raise ValueError(f"The lazy frame has no column {', '.join(map(repr, missing))}.")

    @override
    @property
    def data_context(self) -> Any:
        return dict.fromkeys(self.names)  # (formulaic reads the names, for `.` in a formula)

    @override
    def get_model_matrix(self, spec: Any, drop_rows: Any = None, **spec_overrides: Any) -> Any:
        specs = ModelSpec.from_spec(spec, context=self.layered_context, **spec_overrides)
        columns = used_columns(specs, self.names, self.columns)
        data = self.frame.select(columns).collect().to_native()
        if isinstance(data, pd.DataFrame):  # (dask: formulaic takes text in pyarrow's dtype for numbers)
            data = data.astype({c: object for c in columns if pd.api.types.is_string_dtype(data[c].dtype)})
        return FormulaicMaterializer(data, self.context).get_model_matrix(specs, drop_rows=drop_rows)


class _RemoteNames(Mapping):
    """The names of the columns in a database, which formulaic reads for `.` in a formula, and only then."""

    def __init__(self, *source: Any):
        self.source = source

    @functools.cached_property
    def _names(self) -> list[str]:
        return column_names(*self.source)

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __getitem__(self, name: str) -> Any:
        raise KeyError(name)


class _RemoteContext(LayeredMapping):
    """The names a formula can use. formulaic asks if there are any, which would read the columns of the table."""

    def __bool__(self) -> bool:
        return True


class _RemoteMaterializer(FormulaicMaterializer, PandasMaterializer):
    """The materializer of rows in DuckDB. SQL evaluates the formula, not formulaic: see _remote.py."""

    # formulaic.model_matrix makes one materializer to parse and another to evaluate. Each reads the columns of the
    # table itself, the first only for a formula with `.`: nothing tells that the two belong to one call.
    @override
    def _init(self) -> None:
        self.data = _native(self.data)

    @override
    def __init__(self, data: Any, context: Mapping[str, Any] | None = None, **params: Any):
        # SQL does not see the variables of the caller. formulaic gives them as the frame of the caller, which holds the
        # design, and keeps it in a reference cycle until the garbage collector runs: a connection would stay open.
        super().__init__(data, context if isinstance(context, dict) else None, **params)
        self.layered_context = _RemoteContext(self.layered_context)

    @override
    @property
    def data_context(self) -> Any:
        return _RemoteNames(self.data, self.params.get("table"), self.params.get("dialect"))

    @override
    def get_model_matrix(self, spec: Any, drop_rows: Any = None, **spec_overrides: Any) -> Any:
        specs = ModelSpec.from_spec(spec, context=self.layered_context, **spec_overrides)
        parts = {"rhs": specs} if isinstance(specs, ModelSpec) else {
            k: getattr(specs, k) for k in ("lhs", "rhs") if hasattr(specs, k)}
        if "rhs" not in parts or not all(isinstance(s, ModelSpec) for s in parts.values()):
            raise NotImplementedError("Remote designs do not support formulas of several parts.")
        for s in parts.values():
            if s.structure is not None:
                raise NotImplementedError("A design cannot be applied to new data in DuckDB or Parquet files: read "
                                          "these data into a data frame.")
            if s.output not in (None, "XtX"):
                raise FormulaMaterializationError(f"XtX has no output {s.output!r}, only 'XtX'.")
            if s.na_action is not NAAction.DROP:
                raise NotImplementedError('remote designs drop the rows with a missing value (na_action = "drop").')
        if drop_rows:
            raise NotImplementedError("The rows of a remote design have no order: `drop_rows` needs a data frame.")
        lhs, rhs = parts.get("lhs"), parts["rhs"]
        make = (parquet_design if is_parquet_source(self.data) else relation_design if is_relation(self.data)
                else database_design if is_database(self.data) else remote_design)
        D, y = make(rhs, self.data, response=None if lhs is None else lhs.formula, **self.params)
        x = _RemoteDesignMatrix(D)
        if lhs is None:
            return x
        names = {f.expr for t in lhs.formula for f in t.factors}
        lhs = design(lhs, pd.DataFrame(index=range(1)), numeric=names).model_spec
        return ModelMatrices(lhs=_ResponseMatrix(y, spec=lhs), rhs=x)


class DesignMatrix(ModelMatrix):
    """formulaic's ``ModelMatrix`` around a design: numpy's functions and operators see the design."""

    __array_ufunc__ = None  # (`array * m` and `array @ m` are the operators of the design)

    # (the proxies of wrapt before 2.0 have no `@`)
    def __matmul__(self, other: Any) -> Any:
        return self.__wrapped__ @ _unwrapped(other)

    def __rmatmul__(self, other: Any) -> Any:
        return _unwrapped(other) @ self.__wrapped__

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        return func(*_unwrapped(args), **_unwrapped(kwargs))

    def __reduce_ex__(self, protocol: Any) -> Any:
        return type(self), (self.__wrapped__, self.model_spec)


class _RemoteDesignMatrix(DesignMatrix):
    """The complete model spec needs factor levels, so resolve it on access."""

    @property
    def model_spec(self):
        return self.__wrapped__.model_spec


class _ResponseMatrix(DesignMatrix):
    """The same around the response of a remote design, a RemoteColumn, which has numpy's ``exp()``, ``log()``, ..."""

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        return getattr(ufunc, method)(*_unwrapped(inputs), **_unwrapped(kwargs))


def _unwrapped(x: Any) -> Any:
    if isinstance(x, DesignMatrix):
        return x.__wrapped__
    if type(x) in (list, tuple):
        return type(x)(map(_unwrapped, x))
    if type(x) is dict:
        return {k: _unwrapped(v) for k, v in x.items()}
    return x


def design(spec: ModelSpec, data: Any, context: dict | None = None, numeric: Any = ()) -> Design:
    """The design of a model spec on a data frame. `numeric`: factors that are not evaluated, but columns of ones (a
    remote design: its SQL computes them)."""
    mat = FormulaicMaterializer(data, context=context or {})
    for factor in {f for term in spec.formula for f in term.factors if f.expr in numeric}:
        ones = FactorValues(np.ones(mat.nrows), kind=Factor.Kind.NUMERICAL, spans_intercept=False)
        mat.factor_cache[factor.expr] = EvaluatedFactor(factor=factor, values=ones, variables=set())
    return mat.get_model_matrix(spec.update(output=None, materializer_params=None)).__wrapped__
