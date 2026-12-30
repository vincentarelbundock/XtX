from common import *
import duckdb, scipy.linalg, math
from XtX import *
rng = np.random.default_rng(1); n = 500
d = pd.DataFrame(dict(id=np.arange(n), y=rng.normal(size=n), x=rng.normal(size=n), z=rng.normal(size=n), f=rng.choice(list("abcd"), n), h=rng.choice(list("ABCDEF"), n), w=rng.uniform(size=n)))
con = duckdb.connect(); con.execute("SET threads=1"); con.register("d0", d); con.execute("CREATE TABLE d AS SELECT * FROM d0 ORDER BY id")
D = model_matrix("~ x + z + f", con.table("d"), materializer=XtX.FormulaicMaterializer); D = getattr(D, "__wrapped__", D)
y, w, x = D.column("y"), D.column("w"), D.column("x"); g, h, gl = design_groups(D, "f"), design_groups(D, "h"), design_groups(D, "f", lazy=True)
beta = np.full(D.shape[1], .1); V = np.eye(D.shape[1]); env = {**globals()}
E = """D.T @ D; D.T @ y; D.crossprod(weights=w); (w * D).T @ y; (y - D @ beta).sum(); ((y - D @ beta) ** 2).sum(); D.sum(axis=0); D.mean(axis=0); y.mean(); y.min(); y.max(); y @ y; (y * w).sum(); D.shape; D.n; D.names; quadratic_diagonal(D, V).sum(); gram_diagonal(D)
qr(D).rank; qr(D).coef(y); g.T @ D; g.T @ y; g.T @ h; g.G; g.levels; g.counts; design_statistic(D, "mean", by=g); design_statistic(y, "mean", by=g); design_statistic(D, "max", by=g); design_statistic(D, "sd", by=g); design_statistic(D, "varying", by=g); design_statistic(D, "sum", by=g)
(D - g @ design_statistic(D, "mean", by=g)).T @ (D - g @ design_statistic(D, "mean", by=g)); ((y - g @ design_statistic(y, "mean", by=g)) ** 2).sum(); (g.T @ (y * D)).T @ (g.T @ (y * D)); (gl.T @ (y * D)).T @ (gl.T @ (y * D)); np.linalg.solve(D.T @ D, D.T @ y); ((y - D @ np.linalg.solve(D.T @ D, D.T @ y)) ** 2).sum(); np.exp(y).sum(); np.log(np.abs(y)).mean(); (y > 0).sum(); np.where(1, 1, 0) + (D.T @ y)
column_stack([D, y]).T @ column_stack([D, y]); column_stack([x, y]).sum(axis=0); g.T @ column_stack([D, y]); (y - y.mean()) @ (y - y.mean()); y.sum() / D.n; len(D.T @ y); (D.T @ D).shape; float(y.sum()); f"{float(y.sum()):.2f}"; 1 if y.sum() > 0 else 0; np.sqrt(np.diag(np.linalg.inv(D.T @ D))); (y / w).sum(); (D / w).T @ y; (y - 1).sum(); (-y).sum(); (y ** 3).mean(); g @ design_statistic(y, "mean", by=g); y.sum() + w.sum(); y.collect() if hasattr(y, "collect") else np.asarray(y); np.asarray(D @ beta); np.asarray(D); np.asarray(g.T @ D).sum(axis=0); np.asarray(gl.T @ D)
(D / (g @ design_statistic(D, "max", by=g))).T @ y; (D / (g @ design_statistic(D, "sd", by=g)))[:, 1:].sum(axis=0); np.asarray((column_stack([x, y]) - g @ design_statistic(column_stack([x, y]), "mean", by=g)) / (g @ design_statistic(column_stack([x, y]), "sd", by=g))); design_statistic(g @ design_statistic(y, "mean", by=g), "varying", by=g); design_statistic(2 * (g @ design_statistic(y, "mean", by=g)) + 1, "varying", by=g); design_statistic(y * (g @ design_statistic(y, "mean", by=g)), "varying", by=g)
design_statistic(D, "mean", by=g).values.sum(); np.asarray(design_statistic(D, "mean", by=g).values); design_statistic(D, "mean", by=g).columns; (gl.T @ D).mean(); np.column_stack([gl.T @ y, gl.T @ w]); (gl.T @ D) @ beta; np.linalg.norm(gl.T @ D); (gl.T @ D)[:, 1]; (gl.T @ D).T; (gl.T @ D) / (gl.T @ w)[:, None]; np.isnan(gl.T @ y)
np.cumsum(D.T @ y); (D.T @ y).cumsum(); design_sweep(column_stack([x, y]), column_stack([x, y]).mean(axis=0)).T @ y; y.name; y.sum() is None"""
E = [e.strip() for line in E.split("\n") for e in line.split(";") if e.strip()]
print("remote (DuckDB)"); compare(E, env)
