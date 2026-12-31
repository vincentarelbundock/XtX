"""Both languages give the planner of the C core the same blocks (r/inst/golden/plans.txt), and get the same plans."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from scipy.special import expit

import XtX
from XtX import _plan

PATH = Path(__file__).resolve().parents[2] / "r" / "inst" / "golden" / "plans.txt"
if not PATH.is_file():
    pytest.skip("not in the repository", allow_module_level=True)


def _blocks():
    for block in PATH.read_text().split("\n## ")[1:]:
        name, _, code, *steps = block.strip().split("\n")
        yield pytest.param(code.removeprefix("Python: "), steps, id=name)


def _text(code):
    """A step on each line, with the kinds of its operations, and the program of a pass over the rows."""
    i = np.arange(1, 41)
    x, z, w = i / 10, np.cos(i), 1 + i / 40
    D = design_matrix("~ x + f", pd.DataFrame({"x": x, "f": np.tile(["a", "b"], 20)}))
    names = dict(np=np, inv=np.linalg.inv, expit=expit, gram_diagonal=XtX.gram_diagonal,
                 quadratic_diagonal=XtX.quadratic_diagonal, design_sweep=XtX.design_sweep, D=D, S=w * D,
                 E=XtX.from_array(np.column_stack([np.ones(40), x, z])), w=w, z=z, y=np.sin(i), i=i,
                 b=np.array([.1, .2, .3]), a=np.array([1., 2., 3.]), V=np.eye(3) + .1)
    names["Y"] = np.column_stack([names["y"], z])
    with XtX.design_fuse() as block:
        names["block"], out = block, []
        for line in code.split("; "):
            name, equal, expression = line.partition(" = ")
            if equal and name.isalpha():
                names[name] = eval(expression, names)
            else:
                out.append(eval(line, names))
        steps = block._plan(block._state(out))[1]
        records = block.records
    kinds = {v: k for k, v in _plan.KIND.items()}

    def kind(i):
        return "none" if i < 0 else kinds[records[i][0]]

    def table(rows):
        return "[" + ",".join("[" + ",".join(map(str, row)) + "]" for row in rows) + "]"

    def line(step, s):
        if step != "rows":
            return " ".join([step, *map(kind, s)])
        # NumPy broadcasts a weight as an n-by-1 column where R takes a
        # vector. Only normalize that marker for a matrix-matrix reduction.
        results = table((kind(i), left, right, root, 1 if right >= 0 and rank == 2 else rank, logical)
                        for i, left, right, root, rank, logical in s.results)
        return f"rows designs={len(s.designs)} columns={len(s.inputs)} results={results} ops={table(s.ops)}"

    return [line(step, s) for step, s in steps]


@pytest.mark.parametrize("code, steps", list(_blocks()))
def test_same_plan_as_r(code, steps):
    assert _text(code) == steps
