"""Both languages give the planner of the C core the same blocks (r/inst/golden/plans.txt), and get the same plans."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from scipy.special import expit

import XtX
from XtX import _core, _plan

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
    names = dict(np=np, inv=np.linalg.inv, expit=expit, gram_diagonal=XtX._diagonals.gram_diagonal,
                 quadratic_diagonal=XtX._design.quadratic_diagonal, design_sweep=XtX.design_sweep, D=D, S=w * D,
                 E=XtX.from_array(np.column_stack([np.ones(40), x, z])), w=w, z=z, y=np.sin(i), i=i,
                 b=np.array([.1, .2, .3]), a=np.array([1., 2., 3.]), V=np.eye(3) + .1)
    names["Y"] = np.column_stack([names["y"], z])
    with XtX.design_fuse() as block:
        names["block"], out = block, []
        names["M"] = np.column_stack([np.ones(40), x, z])
        for line in code.split("; "):
            name, equal, expression = line.partition(" = ")
            if equal and name.isalpha():
                names[name] = eval(expression, names)
            else:
                out.append(eval(line, names))
        steps = block._plan(block._state(out))[1]
        opcodes = [block.records[node.offset] for node in block.nodes]
    kinds = {v: k for k, v in _plan.KIND.items()}

    def kind(ids):
        return ["none" if j < 0 else kinds[opcodes[j]] for j in ids]

    def line(step, s):
        if step == "diagonal":
            return kind(s[:1])
        if step == "panel":
            m = s[3]
            return [*kind(s[4:4+m]), "roots", *s[4+2*m:4+3*m], "ranks", *s[4+3*m:4+4*m]]
        if step == "rows":
            m = s[11]
            saved = ["save", *kind(s[12:12+m]), "roots", *s[12+m:12+2*m], "ranks", *s[12+2*m:12+3*m]] if m else []
            return [*kind(s[:3]), "alone" if s[4] == _core.PLAN_NONE else "predicts", *saved,
                    *s[5:11], *s[12 + 3*m + s[10]:]]
        if step == "gram":
            return [*kind(s[:1]), *(v for j in range(3, len(s), 3) for v in (*kind(s[j:j + 1]), s[j + 2]))]
        return [] if step == "again" else kind(s)

    return [" ".join(map(str, [step, *line(step, s)])) for step, s in steps]


@pytest.mark.parametrize("code, steps", list(_blocks()))
def test_same_plan_as_r(code, steps):
    assert _text(code) == steps
