import numpy as np, pandas as pd, XtX, random, warnings, newplan, sys
from XtX import _tile_plan, _tiled
from scipy.special import expit
from formulaic import model_matrix
XtX.options(threads=1); rng = np.random.default_rng(1); n = 300; warnings.simplefilter("ignore")
d = pd.DataFrame(dict(x=rng.normal(size=n), f=rng.choice(list("abc"), n)))
D = [model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer).__wrapped__, XtX.from_array(rng.normal(size=(n, 3)))]
leaves = dict(y=rng.normal(size=n), w=rng.uniform(.1, 1, n), i=rng.integers(0, 3, n), Y=rng.normal(size=(n, 1)), t=rng.normal(size=n) > 0, strided=rng.normal(size=(n, 2))[:, 0])
def make(R):
    env = dict(leaves, np=np, expit=expit, b=np.full(4, .1), b2=np.full(4, .2), D=D[0], X=D[1], c=np.full(3, .1), B=np.full((4, 1), .1))
    lines, names = ["e = D @ b"], ["e", "e", "e", "y", "w", "i", "Y", "t", "strided", "0.5", "2", "1.0"]
    for k in range(R.randint(1, 6)):
        a, z = R.choice(names), R.choice(names)
        rhs = R.choice([f"{a} {R.choice('+-*/')} {z}", f"{a} + e", f"np.{R.choice(['exp','abs','sign','sqrt','log1p','expm1','negative'])}(e)", f"expit({R.choice(names[:3])})", f"e < {z}", f"1.0 - 2.0 * (e < 0)", "D @ b2", "D @ B", "X @ c", f"{a} ** 2", f"np.exp({names[-1] if len(names) > 12 else 'e'})"])
        lines.append(f"v{k} = {rhs}"); names.append(f"v{k}")
    V = [v for v in names if v[0] == "v"] + ["e"]; outs = []
    for k in range(R.randint(1, 4)):
        v, M = R.choice(V), R.choice(["D", "D", "D", "X"]); outs.append(f"o{k}=" + R.choice([f"{M}.crossprod(weights={v})", f"{M}.T @ ({v} * {M})", f"{M}.T @ {v}", f"{M}.T @ {v}", f"({v}).sum()", v if R.random() < .2 else f"{M}.T @ {M}"]))
    return lines, outs, env
def flat(v): return np.asarray(v)
same = diff = both = tiles_new = tiles_old = raised = 0; calls = [0]; real = _tiled.tiled
def spy(*a, **k):
    z = real(*a, **k); calls[0] += z is not None; return z
_tiled.tiled = spy
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    lines, outs, env = make(random.Random(seed)); body = "\n".join(lines)
    def run(block, planner=None):
        e = dict(env); calls[0] = 0
        try:
            if not block: exec(body, e); return {k: flat(v) for k, v in eval(f"dict({', '.join(outs)})", e).items()}, 0
            _tile_plan.fuse_tiles = planner
            with XtX.design_fuse() as out: exec(body, e); out.output(**eval(f"dict({', '.join(outs)})", e))
            return {k: flat(v) for k, v in out.items()}, calls[0]
        except Exception as x: return type(x).__name__, 0
    a, (o, no), (w, nw) = run(False)[0], run(True, newplan.old), run(True, newplan.fuse_tiles); tiles_old += no; tiles_new += nw
    if isinstance(a, str) or isinstance(w, str):
        raised += 1
        if isinstance(a, str) != isinstance(w, str) or isinstance(o, str) != isinstance(w, str): print(seed, "error differs", a if isinstance(a, str) else "", o if isinstance(o, str) else "", w if isinstance(w, str) else "", lines, outs)
        continue
    for k in a:
        for name, z in (("old", o), ("new", w)):
            ok = a[k].shape == z[k].shape and a[k].dtype == z[k].dtype and np.allclose(a[k], z[k], rtol=1e-9, atol=1e-9, equal_nan=True)
            if not ok: diff += 1; print(seed, name, k, a[k].dtype, z[k].dtype, a[k].shape, z[k].shape, lines, outs)
    if no > nw: print(seed, "fewer plans", no, nw, lines, outs)
    same += 1
print(same, "blocks,", raised, "raise,", diff, "differences; row programs run: today", tiles_old, "C plan", tiles_new)
