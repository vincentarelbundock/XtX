"""The packages that only formulas need, imported on first use.

The core (designs from blocks or matrices, their products, groupings and
statistics) uses NumPy and SciPy alone. Formulas go through formulaic, which
needs pandas: only code that a formula has reached uses ``pd`` and ``F``.
"""

from __future__ import annotations

import importlib
import re
from typing import Any


# The versions of formulaic that XtX supports, as in pyproject.toml: at least
# the first, below the second
FORMULAIC = ((1, 2, 1), (2,))


def check_formulaic(version: str) -> None:
    """An error when XtX does not support this version of formulaic (1.3.0.dev1 counts as 1.3.0)."""
    release = tuple(int(i) for i in re.findall(r"\d+", version.split("+")[0])[:3])
    low, high = FORMULAIC
    if not low <= release < high:
        low, high = (".".join(map(str, v)) for v in FORMULAIC)
        raise ImportError(f"XtX needs formulaic {low} or later, below {high}, and version {version} is installed: "
                          f"pip install \"formulaic>={low},<{high}\".")


class _Lazy:
    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attribute: str) -> Any:
        try:
            module = importlib.import_module(self._name, __package__)
        except ModuleNotFoundError as e:
            if e.name is not None and e.name.split(".")[0] in ("formulaic", "pandas"):
                raise ImportError("Formulas need the packages formulaic and pandas: pip install formulaic. "
                                  "XtX.from_array() and XtX.from_blocks() do not.") from e
            raise
        return getattr(module, attribute)


pd = _Lazy("pandas")
F = _Lazy("._formulaic")
