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

The dense matrix that the core fills from this description multiplies a
term's factors in the same order as formulaic, so it is identical to
formulaic's, bit for bit. Anything this module does not describe (a scaled
term, a factor with an encoder of its own) gives formulaic's dense matrix
instead, its numeric factors converted to float64 first.

All this is a materializer, formulaic's way to add an output: a subclass of
its own class for the data (pandas or narwhals), whose last step builds a
design. That step, _build_model_matrix(), is not one of the methods that
formulaic asks a materializer to define, which is why the dependency is
pinned to formulaic 1.x; the tests compare every design with formulaic's own
matrix. The class claims no type of data (SUPPORTS_INPUT), so formulaic only
uses it when asked, and is unchanged for its other users.
"""

from __future__ import annotations

import functools
import itertools
import warnings
from typing import Any

import numpy as np
import pandas as pd
from formulaic import Formula, ModelMatrix, ModelSpec
from formulaic.errors import DataMismatchWarning
from formulaic.materializers import FormulaMaterializer
from formulaic.materializers.pandas import PandasMaterializer
from formulaic.materializers.types import EvaluatedFactor, FactorValues
from formulaic.materializers.base import EncodedTermStructure
from formulaic.model_spec import ModelSpecs
from formulaic.parser.types import Factor
from formulaic.transforms.contrasts import ContrastsState, SASContrasts, TreatmentContrasts
from interface_meta import override

from ._design import Design
from ._pandas import to_pandas
from ._structure import Builder, Structure
from ._structure import Term as Term  # resolve terms in designs pickled before the move

try:  # formulaic >= 1.1
    from formulaic.materializers.types.scoped_term import ScopedTerm  # noqa: F401
except ImportError:  # pragma: no cover
    pass

# Treatment and SAS contrasts as index maps (False: dense tables, for tests)
IMPLICIT = True


def rhs_formula(formula: Any) -> Any:
    """The right-hand side of a formula (a model matrix has no response)."""
    f = formula if isinstance(formula, (ModelSpec, ModelSpecs)) else Formula(formula)
    return f.rhs if not isinstance(f, ModelSpec) and hasattr(f, "rhs") else f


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


def _categorical(spec: ModelSpec, ev: EvaluatedFactor, reduced: bool, drop_rows: list[int]):
    """Codes, levels, contrast table (None with an index map), names, dtypes and index map of a categorical
    factor; None for an encoder other than formulaic's contrasts."""
    encoder = ev.metadata.encoder
    if encoder is not None and (getattr(encoder, "__module__", None) or "").split(".")[0] != "formulaic":
        return None
    raw = _raw(ev.values)
    if isinstance(raw, dict):
        return None
    data = pd.Series(_drop(raw, drop_rows))
    if isinstance(data.dtype, pd.CategoricalDtype):
        codes, values = data.cat.codes.to_numpy(), data.dtype.categories
        levels = values
    else:
        codes, values = pd.factorize(data)
        levels = pd.Series(values).astype("category").cat.categories
    # formulaic's encoder on no rows of a categorical, in a fresh materializer (nothing is taken from the caches of
    # the real one): it finds the levels, records its state and names the columns
    levels = spec.encoder_state.get(ev.expr, (None, {}))[1].get("categories", levels)
    empty = FactorValues(pd.Series(pd.Categorical([], categories=levels)), metadata=ev.metadata)
    encoded = PandasMaterializer(pd.DataFrame(index=range(0)))._encode_evaled_factor(
        EvaluatedFactor(factor=ev.factor, values=empty, variables=ev.variables), spec, [], reduced_rank=reduced)
    state = spec.encoder_state[ev.expr][1]
    if not isinstance(state.get("contrasts"), ContrastsState):
        del spec.encoder_state[ev.expr]  # (formulaic encodes the whole column instead)
        return None
    levels, contrasts = list(state["categories"]), state["contrasts"].contrasts
    names, dtypes = list(encoded), [_dtype(v) for v in encoded.values()]

    # the code of each distinct value among the levels, then of each row (0: missing, or not a level)
    of_value = pd.Categorical(values, categories=levels).codes.astype(np.int32) + 1
    codes = np.append(of_value, np.int32(0))[codes]
    unseen = codes == 0
    extra = bool(unseen.any())
    if extra:
        # values outside the levels (new data): formulaic warns and encodes
        # them as a row of zeros; so does an extra level with a zero row
        warnings.warn(
            f"Data has categories outside of the nominated levels (or that were not seen in "
            f"original dataset) for `{ev.expr}`: their rows are encoded as zeros.",
            DataMismatchWarning,
            stacklevel=4,
        )
        codes[unseen] = len(levels) + 1

    if IMPLICIT and type(contrasts) in (TreatmentContrasts, SASContrasts):
        # each level has its own column, but for the reference level
        cmap = np.full(len(levels) + extra, -1, dtype=np.int32)
        coded = contrasts.get_coding_column_names(levels, reduced_rank=reduced) if names else []
        column = {v: j for j, v in enumerate(coded)}
        cmap[:len(levels)] = [column.get(v, -1) for v in levels]
        return codes, levels, None, names, dtypes, cmap
    table = np.zeros((len(levels) + extra, len(names)), dtype=np.float64, order="F")
    if names:
        # (+ 0.0: a zero is never negative, as in formulaic's product of the dummies and this matrix)
        table[:len(levels)] = contrasts.get_coding_matrix(levels, reduced_rank=reduced).to_numpy() + 0.0
    return codes, levels, table, names, dtypes, None


def _kept_positions(nrows: int, drop_rows: Any) -> np.ndarray:
    """The positions of the rows not in `drop_rows` (a mask: np.setdiff1d sorts, and cost ~24 ms per design at 2e5
    rows)."""
    if not len(drop_rows):
        return np.arange(nrows, dtype=np.intp)
    keep = np.ones(nrows, dtype=bool)
    keep[np.asarray(list(drop_rows), dtype=np.intp)] = False
    return np.flatnonzero(keep).astype(np.intp, copy=False)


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


def _structure(mat: XtXMaterializer, spec: ModelSpec, drop_rows: list[int]) -> Structure | None:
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
                        encoding = _categorical(spec, ev, sf.reduced, drop_rows)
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
                                                    copy=True)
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

    return builder.finish(spec=spec, index=mat.kept_index(drop_rows), backend=mat.backend(), data=mat.source,
                          kept=_kept_positions(mat.nrows, drop_rows), context=mat.kept_context())


class XtXMaterializer(FormulaMaterializer):
    """formulaic's materializer of XtX designs: ``model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)``
    evaluates the formula as formulaic does for the data (pandas, polars, ...) and returns a :class:`Design`, in
    formulaic's ``ModelMatrix``. Its ``model_spec`` makes designs of new data."""

    REGISTER_NAME = "XtX"  # (a ModelSpec keeps the name of its materializer, not the class)
    REGISTER_OUTPUTS = ("XtX",)

    NATIVE: type[FormulaMaterializer]  # formulaic's own class for the data
    native_output: str | None = None  # the output that the spec of the design asks for

    def __new__(cls, data: Any, *args: Any, **kwargs: Any) -> XtXMaterializer:
        if cls is XtXMaterializer:
            cls = _materializer_class(FormulaMaterializer.for_data(data))
        return object.__new__(cls)

    @override
    def _init(self) -> None:
        self.source = self.data  # (formulaic converts some data)
        super()._init()

    def backend(self) -> Any:
        """The implementation narwhals finds for the data (polars, pyarrow, ...), which formulaic's "narwhals"
        output returns; None for pandas, which formulaic encodes itself."""
        if isinstance(self.data, pd.DataFrame):
            return None
        import narwhals as nw

        return nw.from_native(self.source, eager_only=True).implementation

    def kept_index(self, drop_rows: list[int]) -> Any:
        if not isinstance(self.source, pd.DataFrame):
            return None
        return self.source.index.delete(drop_rows) if drop_rows else self.source.index

    def kept_context(self) -> dict | None:
        """The context that the design keeps, for D.column(): the dictionary given to design_matrix(), or, of all
        the variables where model_matrix() was called, those of the formula."""
        if isinstance(self.context, dict):
            return self.context or None
        used = {v.split(".")[0] for e in self.factor_cache.values() for v in e.variables or () if v.source == "context"}
        return {k: self.context[k] for k in used} or None

    @override
    def _build_model_matrix(self, spec: ModelSpec, drop_rows: Any) -> ModelMatrix:
        native = spec.update(materializer=self.NATIVE.REGISTER_NAME,
                             output=self.native_output or self.NATIVE.REGISTER_OUTPUTS[0])
        S = _structure(self, native, drop_rows)
        D = self._dense(native, drop_rows) if S is None else Design(structure=S)
        return ModelMatrix(D, spec=D.model_spec.update(materializer=self.REGISTER_NAME, output="XtX"))

    def _dense(self, spec: ModelSpec, drop_rows: Any) -> Design:
        """The design of formulaic's matrix, for a formula that is not described by a structure. Its numeric factors
        are converted to float64 before formulaic multiplies them: XtX's products are in float64 (int8 a:2 is 200,
        not -56). Categorical factors (C(a) of an integer a) keep their values and level names."""
        self.encoded_cache = {}
        for expr, e in list(self.factor_cache.items()):
            if e.metadata.kind is Factor.Kind.NUMERICAL:
                self.factor_cache[expr] = EvaluatedFactor(factor=e.factor, values=_widen(e.values),
                                                          variables=e.variables)
        mm = super()._build_model_matrix(spec.update(output=self.NATIVE.REGISTER_OUTPUTS[0]), drop_rows)
        D = Design(dense=np.asfortranarray(np.asarray(mm.to_numpy(), dtype=np.float64)), names=list(mm.columns),
                   spec=mm.model_spec.update(output=spec.output), index=self.kept_index(drop_rows),
                   dtypes=_dtypes(mm.__wrapped__), backend=self.backend())
        D._shared = False  # (formulaic's matrix, built from the data)
        D._src = (self.source, _kept_positions(self.nrows, drop_rows), None, self.kept_context())
        return D


@functools.cache
def _materializer_class(native: type[FormulaMaterializer]) -> type[XtXMaterializer]:
    return type(f"XtX{native.__name__}", (XtXMaterializer, native), {"NATIVE": native})


def design(formula: Any, data: Any, context: dict | None = None, numeric: Any = (), omit: Any = (),
           **spec_overrides: Any) -> Design:
    """The design of a formula, or of the model spec of an earlier design, on a data frame. `numeric`: factors that are
    not evaluated, but columns of ones (a remote design: its SQL computes them). `omit`: positions of rows to drop in
    any case (design_matrices())."""
    mat = XtXMaterializer(data, context=context or {})
    spec = ModelSpec.from_spec(rhs_formula(formula), context=mat.layered_context, **spec_overrides)
    if not isinstance(spec, ModelSpec):
        raise NotImplementedError("formulas of several parts are not supported.")
    for factor in {f for term in spec.formula for f in term.factors if f.expr in numeric}:
        ones = FactorValues(np.ones(mat.nrows), kind=Factor.Kind.NUMERICAL, spans_intercept=False)
        mat.factor_cache[factor.expr] = EvaluatedFactor(factor=factor, values=ones, variables=set())
    if spec.output in mat.NATIVE.REGISTER_OUTPUTS:
        mat.native_output = spec.output
    spec = spec.update(output=None)
    return mat.get_model_matrix(spec, drop_rows={int(i) for i in omit}).__wrapped__
