import duckdb, numpy as np, XtX
from formulaic import model_matrix
con = duckdb.connect(); con.execute("CREATE TABLE d AS SELECT i % 3 AS g, i * 1.0 AS x FROM range(30) t(i)")
D = model_matrix("~x", con.table("d"), materializer=XtX.FormulaicMaterializer)
D = getattr(D, "__wrapped__", D)
g = XtX.design_groups(D, "g")
for e in ["range(g.G)", "np.zeros(g.G)", "list(range(D.shape[0]))[:2]", "np.eye(g.G)", "np.arange(12.)[g.G]", "g.G + 1", "'%d' % g.G", "np.zeros((g.G, 2))", "[0] * g.G"]:
    def f(): return eval(e)
    try: a = f()
    except Exception as ex: a = repr(ex)
    try:
        with XtX.design_fuse() as out: out.output(v=f())
        b = out["v"]
    except Exception as ex: b = repr(ex)
    print(e, "|", str(a)[:60].replace("\n"," "), "|", str(b)[:80].replace("\n"," "))
