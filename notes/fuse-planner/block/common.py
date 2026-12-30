"""Compare each expression alone and in a block of design_fuse(). The block returns the value itself."""
import warnings
import numpy as np, pandas as pd, XtX
from formulaic import model_matrix

def plain(v):
    if isinstance(v, (XtX.Design, XtX.DesignColumns, XtX.DesignCombination)): return np.asarray(v)
    if hasattr(v, "toarray"): return v.toarray()
    if isinstance(v, XtX.GroupStatistics): return np.asarray(v.values)
    if isinstance(v, (list, tuple)): return [plain(i) for i in v]
    if isinstance(v, dict): return {k: plain(i) for k, i in v.items()}
    if type(v).__module__.startswith("XtX._remote"):
        return v.collect() if hasattr(v, "collect") else np.asarray(v)
    return v

def same(a, b):
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, (pd.DataFrame, pd.Series)): return type(a) is type(b) and same(a.to_numpy(), b.to_numpy())
    if isinstance(a, np.ndarray) or isinstance(a, np.generic):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind in "OUS" or b.dtype.kind in "OUS": return a.shape == b.shape and bool((a == b).all())
        return a.shape == b.shape and np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
    return a == b and type(a) is type(b)

def attempt(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: return "ok", plain(f())
        except Exception as e: return "ERR", f"{type(e).__name__}: {e}".split("\n")[0]

def block(f, **kw):
    def run():
        with XtX.design_fuse(**kw) as out: out.output(v=f())
        return out["v"]
    return run

def compare(exprs, env, **kw):
    ok, silent, loud = 0, 0, 0
    for e in exprs:
        f = eval("lambda: " + e, env)
        a, b = attempt(f), attempt(block(f, **kw))
        if a[0] == b[0] and (a[0] == "ERR" or same(a[1], b[1])):
            ok += 1; continue
        silent += b[0] == "ok"; loud += b[0] == "ERR"
        print(f"{'WRONG' if b[0]=='ok' else 'error'}  {e[:62]:62} alone {type(a[1]).__name__ if a[0]=='ok' else 'ERR '+a[1][:50]:20} block {str(b[1])[:90]!r}")
    print(f"{ok} of {len(exprs)} the same, {silent} silently different, {loud} errors in the block only\n")
