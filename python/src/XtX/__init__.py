"""XtX: fast and memory-efficient algebra on model matrices.

Build a design matrix from a formula and data with :func:`design_matrix`.
Its matrix is identical, bit for bit, to formulaic's ``model_matrix()``;
its QR factorization is :func:`qr`;
products with it (``D @ B``, ``D.T @ Y``, ``D.crossprod()``, column sums,
:func:`design_products`, :func:`design_statistic`, :func:`gram_operator`)
are computed from the factor codes and numeric columns, without forming
the dense matrix, by the same C kernels as the R package XtX. The settings
(the number of threads, the compression of remote designs) are those of
:func:`options`.
"""

from ._algebra import DesignColumns, DesignCombination
from ._blocks import from_blocks
from ._design import Design, design_finite, design_matrix, design_statistic
from ._gram_operator import gram_operator
from ._groups import Groups, GroupStatistics, design_groups
from ._options import options
from ._matrices import design_matrices
from ._products import design_products, row_kernel
from ._qr import DesignQR, qr
from ._reduce import design_reduce
from ._remote import RemoteDesign
from ._remote_columns import RemoteColumn, where
from ._remote_groups import RemoteGroups
from ._remote_scaled import RemoteScaled

__all__ = [
    "Design",
    "DesignColumns",
    "DesignCombination",
    "DesignQR",
    "RemoteColumn",
    "RemoteDesign",
    "RemoteGroups",
    "RemoteScaled",
    "Groups",
    "GroupStatistics",
    "design_finite",
    "design_groups",
    "design_matrix",
    "from_blocks",
    "design_matrices",
    "design_products",
    "design_reduce",
    "design_statistic",
    "gram_operator",
    "options",
    "qr",
    "row_kernel",
    "where",
]


def __getattr__(name: str):
    if name == "FormulaicMaterializer":  # (on first use: it imports formulaic)
        from ._optional import F

        return F.XtXMaterializer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.0.5"
