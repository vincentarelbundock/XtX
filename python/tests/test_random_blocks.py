"""Random blocks of design_fuse() against the same code outside of a block.

Products of two designs (one of them a changed copy of the other) with vectors of narrow integers, booleans and floats,
which share their weights and operands so that the planner of the core has passes to choose. A block that does not end is
a failure (time limit). ``XTX_TESTS=full`` runs more seeds, ``XTX_SEEDS=1000:3000`` those that you choose.
"""

import _thread
import copy
import re
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from test_differential import seeds

import XtX

CHUNKS = 4  # (for the workers of pytest-xdist)


def random_block(seed):
    """The code of a block, whose vectors from outside go through ``inp``, and its variables."""
    rng = np.random.default_rng(seed)
    n = 60
    coin = lambda p: rng.random() < p  # noqa: E731
    integers = coin(.6)  # (their products wrap)

    def vec():
        t = rng.choice(["i1", "u1"] if integers else ["i1", "i4", "i8", "?", "f4", "f8", "f8"])
        x = (rng.integers(0, 2, n) if t == "?" else rng.integers(1, 120, n)).astype(t)
        return np.column_stack([x, x[::-1]]) if coin(.1) else x

    X = design_matrix("~ x + f", pd.DataFrame({"x": rng.normal(size=n), "f": rng.choice(list("abc"), n)}))
    if coin(.3):
        X = XtX.from_array(np.asarray(X))
    X2 = copy.copy(X)
    if X._dense is not None:
        X2._dense = 2 * X._dense
    env = dict(np=np, XtX=XtX, X=X, X2=X2, b=rng.normal(size=4) / 5, v1=vec(), v2=vec(), v3=vec())
    lines, out = [], []

    def result(code):
        out.append(f"r{len(out) + 1}")
        lines.append(f"{out[-1]} = {code}")

    for i in 1, 2, 3:
        if coin(.8):
            lines.append(f"v{i} = inp(v{i})")
        if coin(.4) and env[f"v{i}"].ndim == 1:
            lines.append(f"v{i} = v{i} + (X @ b > 1e9)")
    k = 3
    w = f"v{rng.integers(1, 4)}"  # (the weights of most products)
    weights = np.array([2, 1, 1, 1, 4, 3, 1, 1, 1, 1, 1, .3, 4, 1])
    for _ in range(rng.integers(3, 9)):
        D = "X2" if coin(.1) else "X"
        a, z = (f"v{i}" for i in rng.integers(1, k + 1, 2))
        last = f"v{k}" if coin(.6) else a
        new = None
        op = rng.choice(14, p=weights / weights.sum())
        if op == 0:
            new = f"{w if coin(.7) else a} * {z}"
        elif op == 1:
            new = f"{a} + {z}"
        elif op == 2:
            new = "X @ b"
        elif op == 3:
            new = f"{a} * {rng.choice(['2', 'np.int8(3)', '.5', 'True'])}"
        elif op == 4:
            result(f"{D}.crossprod(weights={w})")
        elif op == 5:
            result(f"{D}.T @ {last}")
        elif op == 6:
            scale = w if coin(.5) else a
            result(f"{D}.T @ ({D} * {scale})" if coin(.5) else f"({D} * {scale}).T @ v1")
        elif op == 7:
            result(f"{a}.T @ {z}")
        elif op == 8:
            result(f"{a}.sum()")
        elif op == 9:
            result(f"XtX._diagonals.gram_diagonal({D}, weights={a})")
            result(f"{D}.crossprod()")
        elif op == 10:
            for stat in 1., 2.:
                result(f"XtX.design_sweep(X @ b[:, None], {stat})")
        elif op == 11:
            result("X.T @ (X * 2)")
            result("X.crossprod(weights=2)")  # (an error)
        elif op == 12:  # a product and one of its factors
            result(f"{D}.T @ ({z} * {w})")
            result(f"{D}.T @ {z}")
        else:  # a scaled design with its sum
            lines.append(f"S = np.exp({w} * .01) * X")
            result("X.T @ S")
            result(f"X.T @ {last}")
            result("S.sum()")
        if new:
            k += 1
            lines.append(f"v{k} = {new}")
    # What nothing reads does not run in a block, where its error is not one: every vector is read.
    for v in (f"v{i}" for i in range(1, k + 1)):
        made = max((i for i, line in enumerate(lines) if line.startswith(f"{v} = ")), default=None)
        if made is not None and not any(re.search(rf"= .*\b{v}\b", line) for line in lines[made + 1:]):
            result(v)
    # Mix projected, streamed and full results with the row expressions.
    env.update(M=rng.normal(size=(n, 4)), V=rng.normal(size=(4, 4)), idx=rng.integers(4, size=3))
    lines.append("M = inp(M)")
    result(rng.choice(["np.diag(X @ V @ X.T)", "np.diag(M @ X.T)", "(X.T @ X)[np.ix_(idx, idx)]",
                       "np.diag(M.T @ M)", "X.sum(axis=0)", "np.linalg.solve(M.T @ M, b)"]))
    return "\n".join([*lines, f"results = [{', '.join(out)}]"]), env


def value(code, env, block, limit=20.):
    """The results of the code, or its error. It has `limit` seconds."""
    late = threading.Event()

    def stop():
        late.set()
        _thread.interrupt_main()

    timer = threading.Timer(limit, stop)
    timer.start()
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            if not block:
                env = env | {"inp": lambda x: x}
                exec(code, env)
                return env["results"]
            with XtX.design_fuse() as out:
                env = env | {"inp": out.input}
                exec(code, env)
                out.output(**{f"r{i}": x for i, x in enumerate(env["results"])})
            return [out[f"r{i}"] for i in range(len(env["results"]))]
    except KeyboardInterrupt:
        if not late.is_set():
            raise
        return TimeoutError(f"no end after {limit} seconds")
    except Exception as e:
        return e
    finally:
        timer.cancel()


def same(got, want):
    got, want = np.asarray(got), np.asarray(want)
    if got.shape != want.shape or got.dtype != want.dtype:
        return False
    tol = 1e-5 if want.dtype == np.float32 else 1e-9
    a, b = got.astype(float), want.astype(float)
    return np.allclose(a, b, rtol=tol, atol=tol * max(1., np.abs(b).max(initial=0.)), equal_nan=True)


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_block_is_the_same_as_outside(chunk):
    errors = 0
    todo = seeds(500, 20000)[chunk::CHUNKS]
    for seed in todo:
        code, env = random_block(seed)
        want = value(code, env, False)
        got = value(code, env, True)
        if isinstance(want, Exception):
            errors += 1
            ok = isinstance(got, Exception)  # (perhaps that of another operation)
        else:
            ok = not isinstance(got, Exception) and all(map(same, got, want))
        assert ok, f"random_block({seed}):\n{code}\n{got!r}\noutside of a block: {want!r}"
    assert errors <= len(todo) / 2  # (enough blocks have a value)
