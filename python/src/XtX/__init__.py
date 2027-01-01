"""XtX: fast and memory-efficient algebra on model matrices.

Build a design from a formula with formulaic's functions:
``model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)``, for
a data frame, a database table or Parquet files. Its matrix is identical, bit
for bit, to formulaic's own. Without a formula, :func:`from_array` takes a
numeric matrix and :func:`from_blocks` factor codes and numeric columns.
The QR factorization of a design is :func:`qr`; products with it (``D @ B``, ``D.T @ Y``, ``D.crossprod()``,
column sums, :func:`design_statistic`, :func:`gram_operator`)
are computed from the factor codes and numeric columns, without forming
the dense matrix, by the same C kernels as the R package XtX. The settings
(the number of threads, the limit of explicit compression) are those of
:func:`options`.
"""

from ._algebra import DesignColumns, DesignCombination
from ._blocks import from_blocks
from ._design import Design, design_finite, design_statistic, from_array, quadratic_diagonal
from ._cells import design_cells
from ._gram_operator import gram_operator
from ._sweep import design_sweep
from ._groups import Groups, GroupStatistics, design_groups
from ._options import options
from ._diagonals import gram_diagonal
from ._qr import DesignQR, qr
from ._reduce import DesignBatches, design_reduce, from_batches
from ._remote import RemoteDesign
from ._remote_columns import RemoteColumn, column_stack, where
from ._remote_groups import RemoteGroups
from ._remote_scaled import RemoteScaled
from ._prepared import design_compile, design_explain, design_own, design_prepare

__all__ = [
    "Design",
    "DesignBatches",
    "DesignColumns",
    "DesignCombination",
    "DesignQR",
    "RemoteColumn",
    "RemoteDesign",
    "RemoteGroups",
    "RemoteScaled",
    "Groups",
    "GroupStatistics",
    "column_stack",
    "design_cells",
    "design_compile",
    "design_explain",
    "design_finite",
    "design_groups",
    "from_array",
    "from_batches",
    "from_blocks",
    "design_own",
    "design_prepare",
    "design_reduce",
    "design_statistic",
    "design_sweep",
    "gram_diagonal",
    "gram_operator",
    "options",
    "qr",
    "quadratic_diagonal",
    "where",
]


def __dir__() -> list[str]:
    # FormulaicMaterializer is shown where formulaic is installed: what lists the module, as help() does, reads its names
    from importlib.util import find_spec

    return sorted({*globals(), *(["FormulaicMaterializer"] if find_spec("formulaic") else [])})


def __getattr__(name: str):
    if name == "FormulaicMaterializer":  # (on first use: it imports formulaic)
        from ._optional import F

        return F.FormulaicMaterializer
    if name in ("design_matrix", "design_matrices"):  # (until version 0.0.5)
        raise AttributeError(f"XtX.{name}() was removed. For a formula, use formulaic.model_matrix(formula, data, "
                             "materializer=XtX.FormulaicMaterializer); for a numeric matrix, XtX.from_array(X).")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.0.6.dev0"
