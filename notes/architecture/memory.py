"""Run via memory.sh under its virtual memory limit."""
from pathlib import Path
import numpy as np
import XtX
from XtX import design_prepare


def products(X, b):
    z = X @ b
    return dict(v=np.sum(z), g=X.T @ z, H=X.T @ (z[:, None] * X))


XtX.options(threads=1)
p = 24000
step = design_prepare(products, np.ones((8, p)))
b = np.ones(p)
assert step(b=b, outputs="v") == {"v": 8. * p}
result = step(b=b, outputs="g")
assert list(result) == ["g"]
np.testing.assert_array_equal(result["g"], np.full(p, 8. * p))
print("Python", next(s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmHWM:")))
