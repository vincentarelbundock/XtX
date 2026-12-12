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

The dense matrix that the core fills from this description multiplies a
term's factors in the same order as formulaic, so it is identical to
formulaic's, bit for bit. Anything this module does not describe (a scaled
term, a factor of an unknown kind) makes it return None, and the caller
uses formulaic's dense matrix instead (dense(): its numeric factors are
converted to float64 first).

This relies on private methods of formulaic's materializers, which is why
the dependency is pinned to formulaic 1.x; the tests compare every design
with formulaic's own matrix.
"""

from __future__ import annotations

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

try:  # formulaic >= 1.1
    from formulaic.materializers.types.scoped_term import ScopedTerm  # noqa: F401
except ImportError:  # pragma: no cover
    pass


@dataclass
class Component:
    """One component of a term: a categorical factor or a numeric factor."""

    kind: str  # "f" or "n"
    var: int  # index of the factor among the design's variables
    expr: str
    names: list[str]
    codes: np.ndarray | None = None  # int32, 1-based (0: missing or unseen)
    contrast: np.ndarray | None = None  # levels x columns, float64, Fortran
    levels: list[Any] | None = None
    values: np.ndarray | None = None  # n x columns, float64, Fortran
    dtypes: list[np.dtype] = field(default_factory=list)  # of formulaic's encoded columns

    def column_dtypes(self, output: str) -> list[np.dtype]:
        """The dtypes of formulaic's encoded columns for an output: a
        categorical factor's dummies are floats in a sparse matrix."""
        if output == "sparse" and self.kind == "f":
            return [np.dtype(np.float64)] * len(self.names)
        return self.dtypes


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
                comps.append(("f", c.var, c.codes, False, c.contrast))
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
        values = values.to_pandas()  # polars, pyarrow
    return values


def _encode_levels(mat_spec: ModelSpec, ev: EvaluatedFactor, values: Any, reduced: bool) -> dict:
    """formulaic's encoding of `values` for factor `ev` (a fresh materializer,
    so that nothing is taken from the caches of the real one)."""
    scratch = PandasMaterializer(pd.DataFrame(index=range(len(values))))
    fake = EvaluatedFactor(
        factor=ev.factor,
        values=FactorValues(values, metadata=ev.values.__formulaic_metadata__),
        variables=ev.variables,
    )
    return scratch._encode_evaled_factor(fake, mat_spec, [], reduced_rank=reduced)


def _categorical(spec: ModelSpec, ev: EvaluatedFactor, reduced: bool, drop_rows: list[int]):
    """Codes, levels and contrast table of a categorical factor."""
    raw = _raw(ev.values)
    data = _drop(raw, drop_rows)
    state = spec.encoder_state.get(ev.expr, (None, {}))[1]
    if "categories" not in state:
        # formulaic finds the levels from the data; the distinct values give
        # the same levels (a categorical keeps its categories) and set the
        # encoder's state as encoding the whole column would
        series = data if isinstance(data, pd.Series) else pd.Series(data)
        _encode_levels(spec, ev, series.drop_duplicates().reset_index(drop=True), reduced)
        state = spec.encoder_state[ev.expr][1]
    levels = list(state["categories"])
    encoded = _encode_levels(spec, ev, pd.Series(pd.Categorical(levels, categories=levels)), reduced)
    names = list(encoded)
    dtypes = [_dtype(v) for v in encoded.values()]
    codes = pd.Categorical(np.asarray(data, dtype=object) if not isinstance(data, pd.Series) else data,
                           categories=levels).codes.astype(np.int32) + 1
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
    # filled column by column: the table (levels x columns, dense) is the
    # largest object of a many-level factor; no second copy of it
    table = np.zeros((len(levels) + bool(unseen.any()), len(names)), dtype=np.float64, order="F")
    for j, v in enumerate(encoded.values()):
        table[:len(levels), j] = _columns(v)
    return codes, levels, table, names, dtypes


def _evaluate(formula: Any, data: Any, context: dict | None, numeric: Any = (), **spec_overrides: Any):
    """formulaic's materializer for `data`, the model spec and the positions of the rows that `na_action` drops
    (None when the formula is not a single spec). The factors whose expressions are in `numeric` are not
    evaluated: they are numeric columns of ones (a remote design, whose SQL computes them)."""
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
    drop_set: set[int] = set()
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
    variables: dict[str, int] = {}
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
            for sf in st.factors:
                ev = sf.factor
                kind = ev.metadata.kind
                var = variables.setdefault(ev.expr, len(variables))
                if kind is Factor.Kind.CATEGORICAL:
                    codes, levels, table, names, dtypes = _categorical(spec, ev, sf.reduced, drop_rows)
                    comps.append(Component("f", var, ev.expr, names, codes=codes, contrast=table, levels=levels,
                                           dtypes=dtypes))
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
            # formulaic's column names: the product of the factors' columns,
            # the first factor varying fastest
            names = [
                ":".join(p[::-1])
                for p in itertools.product(*(c.names for c in reversed(comps)))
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
