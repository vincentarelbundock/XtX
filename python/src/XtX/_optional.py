"""The packages that only formulas need, imported on first use.

The core (designs from blocks or matrices, their products, groupings and
statistics) uses NumPy and SciPy alone. Formulas go through formulaic, which
needs pandas: only code that a formula has reached uses ``pd`` and ``F``.
"""

from __future__ import annotations

import importlib
from typing import Any


class _Lazy:
    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attribute: str) -> Any:
        try:
            module = importlib.import_module(self._name, __package__)
        except ModuleNotFoundError as e:
            if e.name is not None and e.name.split(".")[0] in ("formulaic", "pandas"):
                raise ImportError("Formulas need the packages formulaic and pandas: pip install \"xtx[formula]\". "
                                  "XtX.from_blocks() and design_matrix() of a numeric matrix do not.") from e
            raise
        return getattr(module, attribute)


pd = _Lazy("pandas")
F = _Lazy("._formulaic")
