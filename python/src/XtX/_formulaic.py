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
  row of each level, obtained by running formulaic's encoder on the levels
  themselves, so that the entries are those formulaic would put in the
  matrix (treatment, sum, Helmert, polynomial or custom contrasts alike).
  Treatment and SAS contrasts (and full dummies) give an index map
  instead, the column of each level's single 1, so that a factor of L
  levels takes O(L) memory rather than an L x (L - 1) table;
* pyfixest's i() gives integer codes of the distinct cells of its variables
  and the encoded row of each cell, obtained by running pyfixest's encoder on
  the cells; the slopes of i(f, x) are a second, numeric component.

The dense matrix that the core fills from this description multiplies a
term's factors in the same order as formulaic, so it is identical to
formulaic's, bit for bit. Anything this module does not describe (a scaled
term, a factor of an unknown kind or encoder) makes it return None, and the caller
uses formulaic's dense matrix instead (dense(): its numeric factors are
converted to float64 first).

This relies on private methods of formulaic's materializers, which is why
the dependency is pinned to formulaic 1.x; the tests compare every design
with formulaic's own matrix.
"""

from __future__ import annotations

import functools
import itertools
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from formulaic import Formula, ModelSpec
from formulaic.errors import DataMismatchWarning
from formulaic.materializers import FormulaMaterializer
from formulaic.materializers.pandas import PandasMaterializer
from formulaic.materializers.types import EvaluatedFactor, FactorValues
from formulaic.model_spec import ModelSpecs
from formulaic.parser.types import Factor
from formulaic.transforms.contrasts import ContrastsState, SASContrasts, TreatmentContrasts

from ._pandas import to_pandas

try:  # formulaic >= 1.1
    from formulaic.materializers.types.scoped_term import ScopedTerm  # noqa: F401
except ImportError:  # pragma: no cover
    pass

# Treatment and SAS contrasts as index maps (False: dense tables, for tests)
IMPLICIT = True
# formulaic encodes a table of levels densely up to this many cells (256 levels), sparsely beyond
_DENSE_CELLS = 256 * 256


@dataclass
class Component:
    """One component of a term: a categorical factor or a numeric factor."""

    kind: str  # "f" or "n"
    var: int  # index of the factor among the design's variables
    expr: str
    names: list[str]
    codes: np.ndarray | None = None  # int32, 1-based (0: missing or unseen)
    contrast: np.ndarray | None = None  # levels x columns, float64, Fortran (None with cmap)
    levels: list[Any] | None = None
    values: np.ndarray | None = None  # n x columns, float64, Fortran
    dtypes: list[np.dtype] = field(default_factory=list)  # of formulaic's encoded columns
    cmap: np.ndarray | None = None  # int32: the column of each level's single 1 (-1: none), for contrast

    @property
    def nrc(self) -> int:
        """The rows of the contrast table (the levels, and a row for unseen values)."""
        return len(self.cmap) if self.cmap is not None else self.contrast.shape[0]

    def dense_contrast(self) -> np.ndarray:
        """The contrast table (built from the index map, when there is one)."""
        if self.cmap is None:
            return self.contrast
        table = np.zeros((len(self.cmap), len(self.names)), dtype=np.float64, order="F")
        rows = np.flatnonzero(self.cmap >= 0)
        table[rows, self.cmap[rows]] = 1.0
        return table

    def core_contrast(self) -> Any:
        """The contrasts as the core takes them: the table, or (index map, columns)."""
        return self.contrast if self.cmap is None else (self.cmap, len(self.names))

    def column_dtypes(self, output: str) -> list[np.dtype]:
        """The dtypes of formulaic's encoded columns for an output: a
        categorical factor's dummies are floats in a sparse matrix."""
        if output == "sparse" and self.kind == "f":
            return [np.dtype(np.float64)] * len(self.names)
        return self.dtypes


def kron_contrasts(fac: list[Component]) -> Any:
    """The Kronecker product of the contrasts of the factors `fac` (the first varying fastest): (index map, columns)
    when every factor has an index map, else the dense table."""
    if len(fac) == 1 and fac[0].cmap is not None:
        return fac[0].cmap, len(fac[0].names)  # (not a copy)
    if fac and all(c.cmap is not None for c in fac):
        m, k = np.zeros(1, dtype=np.int64), 1
        for c in fac:  # (kron(C2, C1): row a2 L1 + a1, column j2 k1 + j1)
            a = c.cmap.astype(np.int64)
            m = np.where((a[:, None] >= 0) & (m[None, :] >= 0), a[:, None] * k + m[None, :], -1).ravel()
            k *= len(c.names)
        return m.astype(np.int32), k
    C = np.ones((1, 1))
    for c in fac:
        C = np.kron(np.asarray(c.dense_contrast(), dtype=np.float64), C)
    return np.asfortranarray(C)


@dataclass
class Term:
    """One scoped term: its first column, its columns and its components."""

    off: int
    names: list[str]
    components: list[Component] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.names)

    def column_dtypes(self, output: str) -> list[np.dtype]:
        """formulaic's dtypes of the columns: the type of the product of
        the factors' columns, in the order of the names."""
        if not self.components:
            # the intercept: ones, integer in a sparse matrix
            return [np.dtype(np.int64 if output == "sparse" else np.float64)]
        if len(self.components) > 1 and any(c.kind == "n" for c in self.components):
            # XtX multiplies numeric variables in float64 (no wraparound or
            # float32 rounding of narrow dtypes, unlike formulaic)
            return [np.dtype(np.float64)] * self.count
        # formulaic multiplies the product by the scale (1): booleans become
        # integers
        return [
            np.result_type(np.result_type(*p[::-1]), np.int64) if np.result_type(*p) == np.bool_
            else np.result_type(*p[::-1])
            for p in itertools.product(*(c.column_dtypes(output) for c in reversed(self.components)))
        ]

    def core(self) -> tuple:
        comps = []
        for c in self.components:
            if c.kind == "f":
                comps.append(("f", c.var, c.codes, False, c.core_contrast()))
            else:
                comps.append(("n", c.var, c.values))
        return (self.off, self.count, comps)


@dataclass
class Structure:
    terms: list[Term]
    names: list[str]
    n: int
    nvar: int
    spec: ModelSpec
    index: Any
    backend: Any = None  # narwhals' implementation of the data, if narwhals encoded it
    data: Any = None  # the data the design was built from (by reference: D.column() reads it)
    kept: Any = None  # positions in `data` of the rows the design kept (after na_action dropped rows)
    context: Any = None  # the extra names of the formula, which D.column() expressions see

    def column_dtypes(self, output: str) -> list[np.dtype]:
        return [dt for t in self.terms for dt in t.column_dtypes(output)]


def rhs_formula(formula: Any) -> Any:
    """The right-hand side of a formula (a model matrix has no response)."""
    if isinstance(formula, (ModelSpec, ModelSpecs)):
        return formula
    f = Formula(formula)
    if hasattr(f, "rhs"):
        return f.rhs
    return f


def _columns(values: Any) -> np.ndarray:
    """A column (or a dict of columns) as a float64 vector."""
    if hasattr(values, "toarray"):  # sparse
        values = values.toarray()
    if isinstance(values, FactorValues):
        values = values.__wrapped__
    if hasattr(values, "to_numpy"):
        values = values.to_numpy()
    return np.asarray(values, dtype=np.float64).reshape(-1)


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


def _drop(values: Any, drop_rows: list[int]) -> Any:
    if not drop_rows:
        return values
    if isinstance(values, (pd.Series, pd.Index)):
        return values.drop(values.index[drop_rows]) if isinstance(values, pd.Series) else values.delete(drop_rows)
    return np.delete(np.asarray(values), drop_rows, axis=0)


def _raw(values: Any) -> Any:
    if isinstance(values, FactorValues):
        values = values.__wrapped__
    if hasattr(values, "to_pandas") and not isinstance(values, (pd.Series, pd.DataFrame)):
        values = to_pandas(values)  # polars, pyarrow
    return values


def _encode_levels(mat_spec: ModelSpec, ev: EvaluatedFactor, values: Any, reduced: bool, sparse: bool = False,
                   drop_rows: Any = (), n: int | None = None) -> dict:
    """formulaic's encoding of `values` for factor `ev` (a fresh materializer,
    so that nothing is taken from the caches of the real one); `sparse`: as
    scipy sparse columns (the encoder state is the same); `n`: the rows of
    `values`, when they are not its length."""
    if sparse:
        mat_spec = mat_spec.update(output="sparse")
    scratch = PandasMaterializer(pd.DataFrame(index=range(len(values) if n is None else n)))
    fake = EvaluatedFactor(
        factor=ev.factor,
        values=FactorValues(values, metadata=ev.values.__formulaic_metadata__),
        variables=ev.variables,
    )
    return scratch._encode_evaled_factor(fake, mat_spec, list(drop_rows), reduced_rank=reduced)


def _index_map(encoded: dict, nlev: int) -> np.ndarray | None:
    """The column of each level's single 1 in formulaic's encoding of the levels (sparse, or dense for a few
    levels), -1 for none (int32); None when a level has another value or several."""
    cmap = np.full(nlev, -1, dtype=np.int32)
    for j, v in enumerate(encoded.values()):
        if hasattr(v, "tocsc"):
            v = v.tocsc()
            v.eliminate_zeros()
            if v.shape != (nlev, 1) or not np.all(v.data == 1.0):
                return None
            rows = v.indices
        else:
            try:
                col = _columns(v)
            except (TypeError, ValueError):
                return None
            if col.shape != (nlev,):
                return None
            rows = np.flatnonzero(col)
            if not np.all(col[rows] == 1.0):
                return None
        if np.any(cmap[rows] >= 0) or len(np.unique(rows)) != len(rows):
            return None
        cmap[rows] = j
    return cmap


@functools.cache  # (fixed for a pandas version; was ~0.6 ms per factor)
def _dummy_dtype() -> np.dtype:
    """The dtype of formulaic's treatment columns (pandas' dummies)."""
    return np.dtype(pd.get_dummies(pd.Series(pd.Categorical(["a"]))).dtypes.iloc[0])


def _factorize(series: pd.Series) -> tuple[np.ndarray, Any] | None:
    """pd.factorize(series) (distinct values in order of first appearance, and the position of each value among
    them) for a column that is not categorical; None with missing values or values it cannot hash. One pass over
    the values, shared by _distinct() and _codes(): the values (strings) are hashed once."""
    if isinstance(series.dtype, pd.CategoricalDtype) or not len(series):
        return None
    try:
        fcodes, uniques = pd.factorize(series)
    except Exception:
        return None
    return None if fcodes.min() < 0 else (fcodes, uniques)


def _distinct(series: pd.Series, fz: Any = None) -> pd.Series:
    """series.drop_duplicates().reset_index(drop=True): the same values in the same order (of first appearance).
    A categorical's from the codes (pd.unique on small integers, not a hash of the values); a plain column's from
    its factorization `fz`; anything else (missing values) as before."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        present = pd.unique(series.cat.codes.to_numpy())
        return pd.Series(pd.Categorical.from_codes(present, dtype=series.dtype))
    if fz is None:
        return series.drop_duplicates().reset_index(drop=True)
    uniques = fz[1]
    return pd.Series(uniques, dtype=series.dtype) if hasattr(uniques, "dtype") else pd.Series(uniques)


def _codes(data: Any, levels: list, fz: Any = None) -> np.ndarray:
    """The code (1-based, int32; 0 for a value outside the levels) of each value of `data`, as
    pd.Categorical(data, categories=levels).codes + 1. A categorical with exactly these categories keeps its
    codes; a plain column is mapped through its factorization `fz`: each distinct value is looked up by the same
    constructor, so that each value gets the code it would get directly."""
    values = data if isinstance(data, pd.Series) else np.asarray(data, dtype=object)
    if isinstance(values, pd.Series) and isinstance(values.dtype, pd.CategoricalDtype):
        cats = values.dtype.categories
        lev = pd.Index(levels)
        if cats.dtype == lev.dtype and cats.equals(lev):
            return values.cat.codes.to_numpy().astype(np.int32) + 1
    elif fz is not None:
        fcodes, uniques = fz
        ucodes = pd.Categorical(uniques, categories=levels).codes.astype(np.int32) + 1
        return ucodes[fcodes]
    return pd.Categorical(values, categories=levels).codes.astype(np.int32) + 1


def _reordered(encoded: dict, distinct: pd.Series, levels: list, state: dict) -> dict | None:
    """formulaic's encoding of the levels (in their order) from its dense encoding of the distinct values, when
    these are the levels in another order: the same columns with their rows reordered, without a second call
    of the encoder (its fixed cost, ~0.5 ms, is most of a small design's). Only for formulaic's encode_contrasts,
    whose row for a value is that of its level (its state holds a ContrastsState); None otherwise."""
    if not isinstance(state.get("contrasts"), ContrastsState) or len(distinct) != len(levels):
        return None
    try:
        pos = pd.Index(levels).get_indexer(distinct)
    except Exception:
        return None
    if np.any(pos < 0) or len(np.unique(pos)) != len(levels):
        return None
    order = np.empty(len(levels), dtype=np.intp)
    order[pos] = np.arange(len(levels))  # the row of distinct that holds each level
    out = {}
    for name, v in encoded.items():
        if isinstance(v, FactorValues):
            v = v.__wrapped__
        if isinstance(v, pd.Series):
            out[name] = v.iloc[order].reset_index(drop=True)
        elif isinstance(v, np.ndarray) and v.ndim == 1:
            out[name] = v[order]
        else:
            return None
    return out


def _is_i(ev: EvaluatedFactor) -> bool:
    """Whether a factor is a call of pyfixest's i(), from the module of its encoder."""
    encoder = ev.metadata.encoder
    return encoder is not None and (getattr(encoder, "__module__", None) or "").split(".")[0] == "pyfixest"


def _is_slope(var2: Any) -> bool:
    """Whether the second variable of i(f, var2) gives slopes: numbers or booleans, unless marked by C()."""
    if isinstance(var2, FactorValues) and var2.__formulaic_metadata__.kind is Factor.Kind.CATEGORICAL:
        return False
    x = pd.Series(_raw(var2))
    return pd.api.types.is_numeric_dtype(x) or (
        pd.api.types.is_object_dtype(x) and pd.api.types.infer_dtype(x, skipna=True) == "boolean")


def _cells(columns: list[pd.Series]) -> tuple[np.ndarray, np.ndarray]:
    """The distinct rows of `columns` in order of first appearance (a missing value is a value): the cell of each
    row (0-based) and the first row of each cell."""
    cell = np.zeros(len(columns[0]), dtype=np.int64)
    for x in columns:
        if isinstance(x.dtype, pd.CategoricalDtype):
            codes, k = x.cat.codes.to_numpy(), len(x.dtype.categories)
        else:
            codes, uniques = pd.factorize(x)
            k = len(uniques)
        cell = pd.factorize(cell * (k + 1) + codes + 1)[0]
    ncell = int(cell.max()) + 1 if len(cell) else 0
    first = np.empty(ncell, dtype=np.intp)
    first[cell[::-1]] = np.arange(len(cell), dtype=np.intp)[::-1]
    return cell, first


def _i_components(spec: ModelSpec, ev: EvaluatedFactor, reduced: bool, drop_rows: list[int],
                  variables: dict) -> list[Component] | None:
    """The components of pyfixest's i(f), i(f, x) or i(f, C(g)); None when its values are not laid out as expected.

    A row of i()'s columns depends on the values of its variables in that row only (x multiplies it), once the levels
    are known. i() finds the levels before the rows with missing values are dropped, so the encoder sees the
    cells of all rows, and the cells that only dropped rows have are dropped by it."""
    values = ev.values.__wrapped__
    slope = None
    if isinstance(values, dict):
        if set(values) != {"__data__", "__var2__"}:
            return None
        parts = dict(values)
        if _is_slope(parts["__var2__"]):
            slope = pd.Series(_raw(parts.pop("__var2__")))
    else:
        parts = {"__data__": values}
    columns = {k: pd.Series(_raw(v)) for k, v in parts.items()}
    try:
        cell, first = _cells(list(columns.values()))
    except TypeError:  # values that cannot be hashed
        return None
    ncell = len(first)

    distinct: dict[str, Any] = {k: x.iloc[first].reset_index(drop=True) for k, x in columns.items()}
    if slope is not None:
        distinct["__var2__"] = pd.Series(np.ones(ncell))
    elif "__var2__" in distinct and isinstance(parts["__var2__"], FactorValues):  # C(g), which marks a factor
        distinct["__var2__"] = FactorValues(distinct["__var2__"], metadata=parts["__var2__"].__formulaic_metadata__)
    kept = _drop(cell, drop_rows)
    used = np.zeros(ncell, dtype=bool)
    used[kept] = True
    encoded = _encode_levels(spec, ev, distinct if isinstance(values, dict) else distinct["__data__"], reduced,
                             drop_rows=np.flatnonzero(~used).tolist(), n=ncell)
    codes = np.cumsum(used)[kept].astype(np.int32)  # (1-based, among the cells of the kept rows)
    nused = int(used.sum())
    cmap = _index_map(encoded, nused) if IMPLICIT else None
    table = None
    if cmap is None:
        table = np.zeros((nused, len(encoded)), dtype=np.float64, order="F")
        for j, v in enumerate(encoded.values()):
            table[:, j] = _columns(v)
    out = [Component("f", variables.setdefault(ev.expr, len(variables)), ev.expr, list(encoded), codes=codes,
                     contrast=table, dtypes=[_dtype(v) for v in encoded.values()], cmap=cmap)]
    if slope is not None:
        x = _drop(slope, drop_rows).to_numpy(dtype=np.float64)
        # its name is part of the names of the first component
        out.append(Component("n", variables.setdefault((ev.expr, "slope"), len(variables)), ev.expr, [""],
                             values=np.array(x, order="F").reshape((-1, 1), order="F"),
                             dtypes=[np.dtype(np.float64)]))
    return out


def _categorical(spec: ModelSpec, ev: EvaluatedFactor, reduced: bool, drop_rows: list[int]):
    """Codes, levels, contrast table (None with an index map), names, dtypes and index map of a categorical
    factor; None for a custom encoder whose levels are not where formulaic's are."""
    raw = _raw(ev.values)
    if isinstance(raw, dict):
        return None
    data = _drop(raw, drop_rows)
    state = spec.encoder_state.get(ev.expr, (None, {}))[1]
    series = data if isinstance(data, pd.Series) else pd.Series(data)
    fz = _factorize(series)
    first = None  # formulaic's dense encoding of the distinct values, when made
    if "categories" not in state:
        # formulaic finds the levels from the data; the distinct values give
        # the same levels (a categorical keeps its categories) and set the
        # encoder's state as encoding the whole column would (sparse: the
        # dense encoding of many levels is levels x levels)
        distinct = _distinct(series, fz)
        # a small table dense: formulaic's sparse encoding splits its matrix
        # into scipy columns, ~1 ms per factor; the state is the same
        width = len(series.dtype.categories) if isinstance(series.dtype, pd.CategoricalDtype) else len(distinct)
        if IMPLICIT and len(distinct) * width <= _DENSE_CELLS:
            try:
                first = _encode_levels(spec, ev, distinct, reduced)
            except Exception as e:
                spec.encoder_state.pop(ev.expr, None)
                try:
                    _encode_levels(spec, ev, distinct, reduced, sparse=True)
                except Exception:
                    raise e from None
        else:
            try:
                _encode_levels(spec, ev, distinct, reduced, sparse=IMPLICIT)
            except Exception:
                if not IMPLICIT:
                    raise
                spec.encoder_state.pop(ev.expr, None)
                first = _encode_levels(spec, ev, distinct, reduced)
        state = spec.encoder_state[ev.expr][1]
        if "categories" not in state:
            del spec.encoder_state[ev.expr]  # (formulaic encodes the whole column instead)
            return None
    levels = list(state["categories"])
    contrasts = getattr(state.get("contrasts"), "contrasts", None)
    cmap = None
    # formulaic's dense encoding of the levels: the encoding of the distinct
    # values in another order, when they are the levels
    dense = None if first is None else _reordered(first, distinct, levels, state)
    if IMPLICIT and type(contrasts) in (TreatmentContrasts, SASContrasts):
        small = len(levels) ** 2 <= _DENSE_CELLS
        encoded = dense if dense is not None else _encode_levels(
            spec, ev, pd.Series(pd.Categorical(levels, categories=levels)), reduced, sparse=not small)
        if small:
            dense = encoded
        cmap = _index_map(encoded, len(levels))
    if cmap is None:
        encoded = dense if dense is not None else _encode_levels(
            spec, ev, pd.Series(pd.Categorical(levels, categories=levels)), reduced)
        dtypes = [_dtype(v) for v in encoded.values()]
    else:
        dtypes = [_dummy_dtype()] * len(encoded)
    names = list(encoded)
    codes = _codes(data, levels, fz)
    unseen = codes == 0
    if unseen.any():
        # values outside the levels (new data): formulaic warns and encodes
        # them as a row of zeros; so does an extra level with a zero row
        warnings.warn(
            f"Data has categories outside of the nominated levels (or that were not seen in "
            f"original dataset) for `{ev.expr}`: their rows are encoded as zeros.",
            DataMismatchWarning,
            stacklevel=4,
        )
        codes[unseen] = len(levels) + 1
    if cmap is not None:
        if unseen.any():
            cmap = np.append(cmap, np.int32(-1))
        return codes, levels, None, names, dtypes, cmap
    # filled column by column: the table (levels x columns, dense) is the
    # largest object of a many-level factor; no second copy of it
    table = np.zeros((len(levels) + bool(unseen.any()), len(names)), dtype=np.float64, order="F")
    for j, v in enumerate(encoded.values()):
        table[:len(levels), j] = _columns(v)
    return codes, levels, table, names, dtypes, None


def _evaluate(formula: Any, data: Any, context: dict | None, numeric: Any = (), omit: Any = (),
              **spec_overrides: Any):
    """formulaic's materializer for `data`, the model spec and the positions of the rows that `na_action` drops
    (None when the formula is not a single spec). The factors whose expressions are in `numeric` are not
    evaluated: they are numeric columns of ones (a remote design, whose SQL computes them). `omit`: positions of
    rows to drop in any case (design_matrices())."""
    mat_cls = FormulaMaterializer.for_data(data)
    mat = mat_cls(data, context=context or {})
    spec = ModelSpec.from_spec(rhs_formula(formula), context=mat.layered_context, **spec_overrides)
    if isinstance(spec, ModelSpecs):
        return None
    spec = spec.update(
        materializer=mat.REGISTER_NAME,
        materializer_params=mat.params,
        output=spec.output if spec.output in mat.REGISTER_OUTPUTS else mat.REGISTER_OUTPUTS[0],
    )
    factors, fe_spec = mat._prepare_factor_evaluation_model_spec(ModelSpecs(spec))
    drop_set: set[int] = {int(i) for i in omit}
    for factor in factors:
        if factor.expr in numeric:
            mat.factor_cache[factor.expr] = EvaluatedFactor(
                factor=factor,
                values=FactorValues(np.ones(mat.nrows), kind=Factor.Kind.NUMERICAL, spans_intercept=False),
                variables=set(),
            )
        mat._evaluate_factor(factor, fe_spec, drop_set)
    return mat, spec, fe_spec, sorted(drop_set)


def _kept_positions(nrows: int, drop_rows: Any) -> np.ndarray:
    """The positions of the rows not in `drop_rows` (a mask: np.setdiff1d sorts, and cost ~24 ms per design at 2e5
    rows)."""
    if not len(drop_rows):
        return np.arange(nrows, dtype=np.intp)
    keep = np.ones(nrows, dtype=bool)
    keep[np.asarray(list(drop_rows), dtype=np.intp)] = False
    return np.flatnonzero(keep).astype(np.intp, copy=False)


def missing_rows(formula: Any, data: Any, context: dict | None = None, **spec_overrides: Any) -> list[int]:
    """The positions in `data` of the rows with a missing value in a variable of the formula."""
    ev = _evaluate(formula, data, context, **spec_overrides)
    if ev is None:
        raise NotImplementedError("formulas of several parts are not supported.")
    return ev[3]


def kept_rows(formula: Any, data: Any, context: dict | None = None, **spec_overrides: Any) -> np.ndarray | None:
    """The positions in `data` of the rows a model matrix keeps (for a design that is not described by a
    structure: it keeps formulaic's dense matrix); None when they cannot be found."""
    try:
        ev = _evaluate(formula, data, context, **spec_overrides)
    except Exception:
        return None
    if ev is None:
        return None
    mat, _, _, drop_rows = ev
    return _kept_positions(mat.nrows, drop_rows)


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


def dense(formula: Any, data: Any, context: dict | None = None, **spec_overrides: Any) -> Any:
    """formulaic's model matrix of `formula` on `data` (for a design that is not described by a structure), with
    its numeric factors converted to float64 before formulaic multiplies them: XtX's products are in float64
    (int8 a:2 is 200, not -56). Categorical factors (C(a) of an integer a) keep their values and level names."""
    ev = _evaluate(formula, data, context, **spec_overrides)
    if ev is None:
        if len(spec_overrides.pop("omit", ())):
            raise NotImplementedError("formulas of several parts are not supported.")
        from formulaic import model_matrix

        return model_matrix(rhs_formula(formula), data, context=context, **spec_overrides)
    mat, spec, fe_spec, drop_rows = ev
    spec.transform_state.update(fe_spec.transform_state)
    for expr, e in list(mat.factor_cache.items()):
        if e.metadata.kind is Factor.Kind.NUMERICAL:
            mat.factor_cache[expr] = EvaluatedFactor(factor=e.factor, values=_widen(e.values),
                                                     variables=e.variables)
    return mat.get_model_matrix(spec, drop_rows=set(drop_rows))


def build(formula: Any, data: Any, context: dict | None = None, numeric: Any = (),
          **spec_overrides: Any) -> Structure | None:
    """The structure of formulaic's model matrix of `formula` on `data`
    (`formula` may also be the ModelSpec of an earlier design), or None
    when it has a term this module does not describe. `numeric`: see _evaluate()."""
    ev = _evaluate(formula, data, context, numeric, **spec_overrides)
    if ev is None:
        return None
    mat, spec, fe_spec, drop_rows = ev
    spec.transform_state.update(fe_spec.transform_state)

    terms_in = mat._cluster_terms(spec.formula, cluster_by=spec.cluster_by)
    if spec.structure:
        scoped = [(s.term, [st.rehydrate(mat.factor_cache) for st in s.scoped_terms]) for s in spec.structure]
    else:
        scoped = list(mat._get_scoped_terms(terms_in, ensure_full_rank=spec.ensure_full_rank))

    n = mat.nrows - len(drop_rows)
    variables: dict[Any, int] = {}
    terms: list[Term] = []
    structure = []
    off = 0
    for term, scoped_terms in scoped:
        term_names: list[str] = []
        for st in scoped_terms:
            if st.scale != 1:
                return None
            if not st.factors:
                t = Term(off=off, names=["Intercept"])
                terms.append(t)
                term_names += t.names
                off += 1
                continue
            comps = []
            factor_names = []  # of the columns of each factor (i() has two components)
            for sf in st.factors:
                ev = sf.factor
                kind = ev.metadata.kind
                if kind is Factor.Kind.CATEGORICAL and _is_i(ev):
                    parts = _i_components(spec, ev, sf.reduced, drop_rows, variables)
                    if parts is None:
                        return None
                    comps += parts
                    factor_names.append(parts[0].names)
                    continue
                var = variables.setdefault(ev.expr, len(variables))
                if kind is Factor.Kind.CATEGORICAL:
                    encoding = _categorical(spec, ev, sf.reduced, drop_rows)
                    if encoding is None:
                        return None
                    codes, levels, table, names, dtypes, cmap = encoding
                    comps.append(Component("f", var, ev.expr, names, codes=codes, contrast=table, levels=levels,
                                           dtypes=dtypes, cmap=cmap))
                elif kind is Factor.Kind.NUMERICAL:
                    encoded = mat._encode_evaled_factor(ev, spec, drop_rows, reduced_rank=sf.reduced)
                    names = list(encoded)
                    if not names:
                        return None
                    vals = np.empty((n, len(names)), dtype=np.float64, order="F")
                    for j, v in enumerate(encoded.values()):
                        col = _columns(v)
                        if col.shape[0] != n:
                            return None
                        vals[:, j] = col
                    comps.append(Component("n", var, ev.expr, names, values=vals,
                                           dtypes=[_dtype(v) for v in encoded.values()]))
                else:
                    return None
                factor_names.append(names)
            # formulaic's column names: the product of the factors' columns,
            # the first factor varying fastest
            names = [
                ":".join(p[::-1])
                for p in itertools.product(*reversed(factor_names))
            ]
            if not names:
                continue
            t = Term(off=off, names=names, components=comps)
            terms.append(t)
            term_names += names
            off += len(names)
        structure.append((term, scoped_terms, term_names))

    if spec.structure:
        for s, (_, _, names) in zip(spec.structure, structure):
            if list(s.columns) != names:
                return None
    else:
        from formulaic.model_spec import EncodedTermStructure

        spec = spec.update(
            structure=[
                EncodedTermStructure(term, [st.copy(without_values=True) for st in sts], names)
                for term, sts, names in structure
            ]
        )

    index = None
    if isinstance(data, pd.DataFrame):
        index = data.index.delete(drop_rows) if drop_rows else data.index
    names = [nm for t in terms for nm in t.names]
    kept = _kept_positions(mat.nrows, drop_rows)
    return Structure(terms=terms, names=names, n=n, nvar=len(variables), spec=spec, index=index,
                     backend=narwhals_backend(data), data=data, kept=kept, context=context)


def narwhals_backend(data: Any) -> Any:
    """The implementation narwhals finds for a data frame (polars, pyarrow,
    ...), which formulaic's "narwhals" output returns; None for pandas,
    which formulaic encodes itself."""
    if isinstance(data, pd.DataFrame) or isinstance(data, dict):
        return None
    try:
        import narwhals as nw

        return nw.from_native(data, eager_only=True).implementation
    except Exception:
        return None
