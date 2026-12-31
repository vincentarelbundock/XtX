"""Run an already compiled row expression without allocating row intermediates."""

import numpy as np

from . import _core
from ._design import Design
from ._numpy import unwrap


def tiled(design, beta, ops, inputs, g=-1, h=-1, total=-1, panel=None):
    """Return X' diag(h) X, X' g and sum(total), or None for ordinary evaluation.

    Instructions are integer triples (opcode, a, b) from xtx_expr_program.
    Inputs are scalars or contiguous double vectors, and -1 omits a root.
    A panel supplies two rows of operation kinds and expression roots
    instead of the three fixed outputs.
    """
    d = unwrap(design)
    if not isinstance(d, Design) or d._scale is not None or not d.n or not d.p:
        return None
    if beta is not None and (type(beta) is not np.ndarray or beta.shape != (d.p,) or beta.dtype != np.float64):
        return None
    for v in inputs:
        if type(v) in (int, float, np.float64):
            continue
        if (type(v) is not np.ndarray or v.shape != (d.n,) or v.dtype != np.float64
                or not v.flags.c_contiguous or not v.flags.aligned):
            return None
    if d._dense is not None:
        x = d._dense
        if not (x.flags.aligned and x.flags.forc and x.dtype == np.float64):
            return None
    elif d.structured:
        x = d._core_design()
    else:
        return None
    instructions = np.asarray(ops, dtype=np.intc, order="C")
    args = x, beta, instructions, tuple(inputs), g, h, total, d._threads()
    return _core.tile_expr(*args) if panel is None else _core.tile_expr(*args, panel)
