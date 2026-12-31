"""Inspect main paths using only the in-memory planner."""
import numpy as np
import XtX

rng = np.random.default_rng(380)
a = rng.normal(size=(40, 8))
b = rng.normal(size=8)
v = rng.normal(size=(8, 8))
print("kind,demand,producer_stage,steps")
for kind in ("plain", "design"):
    design = XtX.from_array(a)
    with XtX.design_fuse() as f:
        x = f.input(a) if kind == "plain" else design
        g = x.T @ x
        z = x @ v @ x.T
        q = f.input(a) @ x.T
        for name, producer, value in [
            ("column", g, g[:, 2]), ("entry", g, g[2, 3]), ("pair", g, g[[2, 4], [0, 1]]),
            ("diagonal", g, np.diag(g)), ("trace", g, np.trace(g)),
            ("trace_via_sum", g, np.sum(np.diag(g))), ("sum", g, np.sum(g)),
            ("action", g, g @ b), ("quadratic", g, b @ g @ b),
            ("prediction", z, np.diag(z)), ("prediction_trace", z, np.trace(z)),
            ("product", q, np.diag(q)), ("diagonal_full", g, (np.diag(g), g))]:
            stages, steps = f._plan(f._state(value))
            print(kind, name, stages[producer.number], "+".join(k for k, _ in steps), sep=",")
