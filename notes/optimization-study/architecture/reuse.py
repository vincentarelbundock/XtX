"""Count dense Gram calls for two equivalent requests in one graph."""
from unittest.mock import patch

import numpy as np
import XtX
from XtX import _design

a = np.arange(12.0).reshape(6, 2)
D = _design.from_array(a)
with patch.object(_design, "_dense_gram", wraps=_design._dense_gram) as gram:
    with XtX.design_fuse() as out:
        p = XtX.design_products(D, outputs="xtx")
        out.output(products=p["xtx"], ordinary=D.crossprod())
    print("Dense Gram calls for overlapping requests:", gram.call_count)
np.testing.assert_allclose(out["products"], a.T @ a)
np.testing.assert_allclose(out["ordinary"], a.T @ a)
