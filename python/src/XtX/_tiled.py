"""Run an already compiled row expression without allocating row intermediates."""

import numpy as np

from . import _core
from ._design import Design
from ._numpy import unwrap


def tiled(design, beta, ops, inputs, g=-1, h=-1, total=-1):
    """Return X' diag(h) X, X' g and sum(total), or None for ordinary evaluation.

    Instructions are integer triples (opcode, a, b) from xtx_expr_program.
    Inputs are scalars or contiguous double vectors, and -1 omits a root.
    """
    d = unwrap(design)
    if not isinstance(d, Design) or d._scale is not None or not d.n or not d.p:
        return None
    if beta is not None and (type(beta) is not np.ndarray or beta.shape != (d.p,) or beta.dtype != np.float64):
        return None
    for x in inputs:
        if type(x) in (int, float, np.float64):
            continue
        if (type(x) is not np.ndarray or x.shape != (d.n,) or x.dtype != np.float64
                or not x.flags.c_contiguous or not x.flags.aligned):
            return None
    if d._dense is not None:
        if not d._dense.flags.f_contiguous:
            return None
        terms = None
    elif d.structured:
        terms = d._core_terms()
    else:
        return None
    instructions = np.asarray(ops, dtype=np.intc, order="C")
    return _core.tile_expr(d.n, d.p, terms, d._dense, beta, instructions, tuple(inputs),
                           g, h, total, d._threads())
