"""Lower a local gradient, optional Hessian and value into a bounded row program."""
from __future__ import annotations

import operator

import numpy as np

from ._graph import _Node, _missing
from ._numpy import unwrap

# Opcodes in the shared tile expression evaluator. Match the actual ufunc,
# never an unrelated function with the same name or a reduction method.
_UFUNCS = {
    np.add: 3, np.subtract: 4, np.multiply: 5, np.divide: 6, np.power: 7,
    np.negative: 8, np.exp: 9, np.log: 10, np.log1p: 11, np.expm1: 12,
    np.sqrt: 13, np.absolute: 14, np.sign: 16, np.less: 17,
}
_OPERATORS = {operator.add: 3, operator.sub: 4, operator.mul: 5, operator.truediv: 6, operator.pow: 7,
              operator.neg: 8, operator.abs: 14}


class _Unsupported(Exception):
    pass


class _Program:
    def __init__(self, design):
        self.d = design
        self.beta = None
        self.ops = []
        self.inputs = []
        self.memo = {}
        self.internal = set()

    def emit(self, op, a=-1, b=-1):
        if len(self.ops) >= 128:
            raise _Unsupported
        self.ops.append((op, a, b))
        return len(self.ops) - 1

    def compile(self, x):
        """Return instruction number and rank (scalar, vector, or single column)."""
        if id(x) not in self.memo:
            self.memo[id(x)] = self._compile(x)
        return self.memo[id(x)]

    def _compile(self, x):
        if isinstance(x, _Node) and x.value is not _missing:
            x = x.value
        if not isinstance(x, _Node):
            if type(x) is np.ndarray and x.dtype == np.float64 and x.flags.c_contiguous and (
                    x.shape == (self.d.n,) or x.shape == (self.d.n, 1)):
                rank = x.ndim
                x = x.reshape(-1)
            elif type(x) in (float, np.float64) or (type(x) is int and abs(x) <= 2**53):
                rank, x = 0, float(x)
            else:
                raise _Unsupported
            self.inputs.append(x)
            return self.emit(2, len(self.inputs) - 1), rank
        if x.kw or len(self.internal) >= 128:
            raise _Unsupported
        self.internal.add(x.number)
        if x.name == "input":
            return self.compile(x.args[0])
        if x.fun is operator.matmul and unwrap(x.args[0]) is self.d:
            beta = x.args[1]
            if isinstance(beta, _Node):
                beta = beta.value
            if (type(beta) is not np.ndarray or beta.dtype != np.float64 or
                    beta.shape not in ((self.d.p,), (self.d.p, 1)) or
                    (self.beta is not None and beta is not self.beta)):
                raise _Unsupported
            self.beta = beta
            return self.emit(1), beta.ndim
        op = _OPERATORS.get(x.fun)
        if op is None and getattr(x.fun, "__name__", None) == "__call__":
            ufunc = getattr(x.fun, "__self__", None)
            op = _UFUNCS.get(ufunc)
            if x.name == "expit":
                from scipy.special import expit

                if ufunc is expit:
                    op = 15
        if op is None:
            raise _Unsupported
        a, rank = self.compile(x.args[0])
        if 8 <= op <= 16:
            if not rank or len(x.args) != 1 or self.ops[a][0] == 17:
                raise _Unsupported
            return self.emit(op, a), rank
        if len(x.args) != 2:
            raise _Unsupported
        b, other = self.compile(x.args[1])
        # A comparison produces a NumPy boolean array. The evaluator can
        # consume it as 0/1 only where NumPy promotes it to double, e.g.
        # 1.0 - mask. Boolean addition and unary operations differ.
        for i, j, dim, arg in ((a, b, other, x.args[1]), (b, a, rank, x.args[0])):
            if self.ops[i][0] == 17:
                if self.ops[j][0] == 17 or (not dim and type(arg) not in (float, np.float64)):
                    raise _Unsupported
        # NumPy broadcasts (n,) and (n,1) into an n-by-n matrix.
        if not (rank or other) or (rank and other and rank != other):
            raise _Unsupported
        return self.emit(op, a, b), rank or other


def _match(d, gram, weight, scale, rhs, totals, roots, users):
    program = _Program(d)
    if scale is not None:
        program.internal.add(scale.number)
    h = -1
    if gram is not None:
        h, h_rank = program.compile(weight)
        if not h_rank:
            return
    g, rank = program.compile(rhs.args[1])
    if not rank or (gram is None and all(op == 2 for op, _, _ in program.ops)):
        return
    value, total = -1, None
    # Follow dependencies of the optional scalar loss to find a shared predictor.
    for node in totals:
        todo = list(node.deps)
        seen = set()
        while todo:
            i = todo.pop()
            if i in program.internal:
                value, _ = program.compile(node.args[0])
                if program.ops[value][0] == 17:
                    return  # The sum of booleans is an integer.
                total = node
                break
            if i not in seen:
                seen.add(i)
                todo.extend(node.graph.nodes[i].deps)
        if total is not None:
            break
    allowed = program.internal | {rhs.number}
    if gram is not None:
        allowed.add(gram.number)
    if total is not None:
        allowed.add(total.number)
    if roots.intersection(program.internal) or any(users[i] - allowed for i in program.internal):
        return
    return program, h, g, rank, value, total


def _plans(nodes, stages, roots):
    from ._design import Design, Transposed

    grams, responses, totals = {}, {}, []
    users = {}
    for n, stage in zip(nodes, stages):
        if stage < 0 or n.value is not _missing:
            continue
        for i in n.deps:
            users.setdefault(i, set()).add(n.number)
        if n.name == "sum" and not n.kw and len(n.args) == 1 and isinstance(n.args[0], _Node):
            totals.append(n)
        elif (n.name == "crossprod" and len(n.args) == 1 and n.kw.keys() == {"weights"}
              and type(n.args[0]) is Design and n.fun is Design.crossprod.__wrapped__):
            d = n.args[0]
            grams[id(d)] = n, n.kw["weights"], None
        elif n.fun is operator.matmul and type(n.args[0]) is Transposed:
            d, right = n.args[0].design, n.args[1]
            if type(d) is not Design:
                continue
            if isinstance(right, _Node) and right.fun is operator.mul and right.value is _missing:
                a, b = right.args
                if unwrap(a) is d or unwrap(b) is d:
                    grams[id(d)] = n, b if unwrap(a) is d else a, right
                    continue
            responses.setdefault(id(d), []).append(n)
    for key, candidates in responses.items():
        d = candidates[0].args[0].design
        gram, w, scale = grams.get(key, (None, None, None))
        if d._scale is not None:
            continue
        for rhs in candidates:
            if gram is None and not isinstance(rhs.args[1], _Node):
                continue
            try:
                plan = _match(d, gram, w, scale, rhs, totals, roots, users)
            except _Unsupported:
                continue
            if plan is not None:
                yield gram, rhs, plan
                break


def fuse_tiles(nodes, stages, roots, *, preview=False):
    """Replace successful output nodes before scheduling the remaining graph."""
    if not any(stage >= 0 and n.fun is operator.matmul for n, stage in zip(nodes, stages)):
        return False
    # Finite underflow in the compiled program cannot signal NumPy warnings.
    if np.geterr()["under"] != "ignore":
        return False
    fused = False
    for gram, rhs, (program, h, g, rank, value, total) in _plans(nodes, stages, roots):
        if preview:
            return True
        from ._tiled import tiled

        beta = None if program.beta is None else program.beta.reshape(-1)
        result = tiled(program.d, beta, program.ops, program.inputs, g=g, h=h, total=value)
        if result is None:
            continue
        a, b, scalar = result
        if gram is not None:
            gram.value = a
        rhs.value = b if rank == 1 else b[:, None]
        if total is not None:
            total.value = np.float64(scalar)
        fused = True
    return fused
