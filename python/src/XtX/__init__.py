"""XtX: fast and memory-efficient algebra on model matrices.

Build a design matrix from a formula and data with :func:`design_matrix`.
Its matrix is identical, bit for bit, to formulaic's ``model_matrix()``;
its QR factorization is :func:`qr`;
products with it (``D @ B``, ``D.T @ Y``, ``D.crossprod()``, column sums,
:func:`quadratic_diagonal`, :func:`bilinear_diagonal`,
:func:`gram_diagonal`, :func:`augmented_gram`, :func:`design_statistic`)
are computed from the factor codes and numeric columns, without forming
the dense matrix, by the same C kernels as the R package XtX. The settings
(the number of threads, the compression of remote designs) are those of
:func:`options`.
"""

from ._algebra import DesignColumns, DesignCombination
from ._diagonals import bilinear_diagonal, gram_diagonal
from ._design import (
    Design,
    augmented_gram,
    design_finite,
    design_matrix,
    design_statistic,
    quadratic_diagonal,
)
from ._groups import Groups, design_groups
from ._options import options
from ._qr import DesignQR, qr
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
    "design_finite",
    "design_groups",
    "design_matrix",
    "design_statistic",
    "augmented_gram",
    "bilinear_diagonal",
    "gram_diagonal",
    "options",
    "qr",
    "quadratic_diagonal",
    "where",
]

__version__ = "0.0.1"
